"""
orchestrator.py

Gün 15 — Uçtan Uca Entegrasyon (Backend)

Router (Gün 14) zaten şunu yapıyor: sınıflandırma -> SQL/RAG motorları ->
sonuçları birleştirme. Bu dosyanın amacı router'ı ÇAĞIRAN, tek bir dış yüzey
(soruyu_isle) sunan ve router'ın veya altındaki motorların ürettiği HER
TÜRLÜ hatayı (bağlantı kopması, timeout, boş sonuç vb.) yakalayıp
kullanıcıya anlaşılır bir mesajla döndüren bir "orkestrasyon" katmanıdır.
Streamlit arayüzü (Gün 16-18) da yalnızca bu dosyadaki soruyu_isle()
fonksiyonunu çağıracak — router'ı, SQL motorunu ya da RAG zincirini
doğrudan bilmesine gerek kalmayacak.

Neden ayrı bir katman? intent_router.py zaten kendi içindeki node'larda
(_sql_calistir_node, vb.) hataları yakalayıp state'e yazıyor — ama bunlar
SADECE "motor çalıştı ama SQL/embedding sırasında beklenen bir hata oldu"
senaryolarını kapsıyor (örn. yanlış kolon adı). Ollama sunucusuna hiç
ulaşılamaması, PostgreSQL konteynerinin kapalı olması ya da Qdrant'ın
ayakta olmaması gibi ALT YAPI seviyesindeki çökmeler ise router'ın
LangGraph akışının dışında, Python seviyesinde exception olarak patlar ve
hiçbir node bunu yakalamaz. soruyu_isle() bu boşluğu dolduruyor: router'ı
try/except içine alıp bu tür çökmelerde de programı hiç kapatmadan,
kullanıcıya "ne olduğunu" açıklayan bir mesaj döndürüyor.

Ele alınan senaryolar:
    1) Ollama sunucusuna bağlanılamaması / timeout (requests.exceptions.*)
    2) PostgreSQL'e bağlanılamaması (sqlalchemy OperationalError)
    3) Qdrant'a bağlanılamaması (bağlantı reddi / bilinmeyen yanıt)
    4) Router'ın SQL veya RAG dalında zaten yakaladığı hatalar (state["hata"])
       -> bunlar zaten dogal_dil_yanit yerine hata metnini nihai_yanit'e
       taşıyor, orchestrator bunu olduğu gibi kullanıcıya iletir.
    5) Düşük relevance skoru / boş sonuç -> RAG zaten "Bu konuda elimde
       yeterli bilgi yok." döndürüyor, SQL zaten "Sorgu sonucu boş" diyor;
       orchestrator bunları hata SAYMAZ, normal (başarılı=True) yanıt olarak
       geçirir çünkü sistem doğru çalışmış, sadece veri yok.
    6) Router boş/None bir nihai_yanit döndürürse (beklenmedik durum) ->
       çökmek yerine açık bir "yanıt üretilemedi" mesajı döner.

Kullanım (CLI):
    python orchestrator.py "Ahmet Yılmaz'ın son faturası ne kadar?"
    # ya da parametresiz çalıştırıp interaktif modda soru sorulabilir:
    python orchestrator.py
"""

import json
import os
import sys
import threading
import time
import traceback

import requests
from sqlalchemy.exc import OperationalError as SQLAlchemyOperationalError

from config import settings
from logging_config import get_logger
from router.intent_router import soruyu_yonlendir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Performans optimizasyonu #4 — basit soru önbelleği (cache)
#
# Yalnızca document_query (saf RAG) sonuçları önbelleğe alınıyor. structured_query
# ve hybrid_query önbelleklenMİYOR çünkü sql_sonuc içinde pandas DataFrame
# taşınabiliyor — bu doğrudan JSON'a yazılamaz (TypeError) ve zaten SQL
# sonuçları anlık veritabanı durumuna bağlı olduğundan eskimiş (stale) bir
# cevabı önbellekten dönmek yanıltıcı olurdu. document_query'de ise kaynak
# dokümanlar sohbet boyunca değişmediğinden aynı soruya iki kez LLM'e
# gitmeden aynı cevabı vermek güvenli.
# ---------------------------------------------------------------------------
_CACHE_DOSYASI = os.path.join(os.path.dirname(__file__), ".soru_onbellegi.json")
_ONBELLEK: dict[str, dict] = {}
_onbellek_kilidi = threading.Lock()


def _soru_normallestir(soru: str) -> str:
    return soru.strip().lower()


def _onbellek_yukle() -> None:
    global _ONBELLEK
    try:
        with open(_CACHE_DOSYASI, "r", encoding="utf-8") as f:
            _ONBELLEK = json.load(f)
        logger.info("Soru önbelleği yüklendi (%d kayıt).", len(_ONBELLEK))
    except (FileNotFoundError, json.JSONDecodeError):
        _ONBELLEK = {}


def _onbellek_kaydet() -> None:
    try:
        with open(_CACHE_DOSYASI, "w", encoding="utf-8") as f:
            json.dump(_ONBELLEK, f, ensure_ascii=False, indent=2)
    except OSError as e:
        logger.warning("Soru önbelleği diske yazılamadı: %s", e)


_onbellek_yukle()


# ---------------------------------------------------------------------------
# Performans optimizasyonu #5 — Ollama'yı "sıcak" tutma
#
# Ollama, keep_alive süresi (settings.ollama_keep_alive) dolduğunda modeli
# bellekten atıyor; bir sonraki soruda model diskten tekrar yüklenirken
# ~150-200 sn'lik bir gecikme yaşanıyordu (proje boyunca ölçülen değer).
# Bu arka plan thread'i, keep_alive süresinden daha SIK aralıklarla minik bir
# "ping" isteği göndererek modeli sürekli sıcak tutuyor, böylece kullanıcı
# hiçbir zaman bu soğuk-yükleme cezasını ödemiyor.
# ---------------------------------------------------------------------------
_ISINMA_ARALIGI_SN = 20 * 60  # keep_alive (30 dk) 'den daha kısa
_isinma_thread_baslatildi = False
_isinma_kilidi = threading.Lock()


def _modeli_sicak_tut() -> None:
    while True:
        time.sleep(_ISINMA_ARALIGI_SN)
        try:
            requests.post(
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": settings.ollama_model,
                    "prompt": "ping /no_think",
                    "stream": False,
                    "keep_alive": settings.ollama_keep_alive,
                },
                timeout=30,
            )
            logger.info("Ollama ısınma ping'i gönderildi.")
        except Exception as e:
            logger.warning("Ollama ısınma ping'i başarısız: %s", e)


def _isinma_thread_baslat() -> None:
    global _isinma_thread_baslatildi
    with _isinma_kilidi:
        if _isinma_thread_baslatildi:
            return
        threading.Thread(target=_modeli_sicak_tut, daemon=True).start()
        _isinma_thread_baslatildi = True
        logger.info("Ollama ısınma thread'i başlatıldı (her %d dk'da bir ping).", _ISINMA_ARALIGI_SN // 60)


_isinma_thread_baslat()


def _dostane_hata_mesaji(e: Exception) -> str:
    """Teknik exception'ı, kullanıcının (ya da rapor okuyan birinin) anlayacağı
    Türkçe bir cümleye çevirir. Sınıf adına göre string eşleştirme de
    kullanılıyor (isinstance yerine/yanında) çünkü qdrant-client'ın hata
    sınıfları sürüm arası değişebiliyor — import path'e bağlı kalıp modülün
    hiç açılmamasındansa, daha esnek ama biraz daha az kesin bir kontrol
    tercih edildi."""
    sinif_adi = type(e).__name__

    if isinstance(e, requests.exceptions.ConnectionError):
        return (
            f"Ollama sunucusuna ({settings.ollama_base_url}) bağlanılamadı. "
            "Sunucunun ayakta olduğundan ve ağ bağlantısından (VPN/Ethernet, doğru subnet) emin olun."
        )
    if isinstance(e, requests.exceptions.Timeout):
        return (
            f"Ollama sunucusundan {settings.ollama_timeout_sn} saniye içinde yanıt alınamadı. "
            "Model çok yavaş yanıt veriyor olabilir ya da sunucu aşırı yüklü olabilir, tekrar deneyin."
        )
    if isinstance(e, SQLAlchemyOperationalError):
        return (
            "PostgreSQL veritabanına bağlanılamadı. Docker konteynerinin çalıştığından emin olun "
            "(`docker compose ps`, gerekirse `docker compose up -d`)."
        )
    if "qdrant" in sinif_adi.lower() or "unexpectedresponse" in sinif_adi.lower() or isinstance(e, ConnectionRefusedError):
        return "Qdrant vektör veritabanına bağlanılamadı. Qdrant konteynerinin çalıştığından emin olun."
    if isinstance(e, KeyError):
        return f"Beklenen bir veri alanı bulunamadı ({e}). Bu muhtemelen bir kod hatası, geliştiriciye bildirin."

    return f"Beklenmeyen bir hata oluştu ({sinif_adi}): {e}"


def soruyu_isle(soru: str) -> dict:
    """
    Uçtan uca tek giriş noktası. Router'ı (ve dolayısıyla SQL motorunu,
    RAG zincirini) çağırır; herhangi bir seviyede yakalanmamış bir exception
    patlarsa programı ÇÖKERTMEDEN, standart bir hata sözlüğü döner.

    Dönen dict (her zaman aynı anahtarlarla, CLI/Streamlit tek sözleşmeye
    göre çalışabilsin diye):
        soru: str
        basarili: bool          -> pipeline çökmeden tamamlandıysa True
                                    (yanıt "bilgi yok"/boş olsa bile True olabilir)
        intent: str | None
        yanit: str              -> kullanıcıya gösterilecek metin
        sure_sn: float
        sql_sonuc: dict | None
        rag_sonuc: dict | None
        hata: str | None        -> yalnızca gerçek bir çökme olduysa dolu
    """
    baslangic = time.time()

    onbellek_anahtari = _soru_normallestir(soru)
    with _onbellek_kilidi:
        onbellekten = _ONBELLEK.get(onbellek_anahtari)
    if onbellekten is not None:
        sure = time.time() - baslangic
        logger.info("Soru önbellekten yanıtlandı (%.2f sn): %r", sure, soru)
        onbellekten = dict(onbellekten)
        onbellekten["sure_sn"] = round(sure, 2)
        return onbellekten

    try:
        sonuc = soruyu_yonlendir(soru)
        sure = time.time() - baslangic

        yanit = sonuc.get("nihai_yanit")
        if not yanit:
            yanit = "Sorunuz işlendi ancak bir yanıt üretilemedi. Lütfen soruyu farklı ifade edip tekrar deneyin."
            logger.warning("Router boş nihai_yanit döndürdü. Soru: %r, ham sonuç: %r", soru, sonuc)

        logger.info("Soru %.1f sn içinde yanıtlandı (intent=%s).", sure, sonuc.get("intent"))
        sonuc_dict = {
            "soru": soru,
            "basarili": True,
            "intent": sonuc.get("intent"),
            "yanit": yanit,
            "sure_sn": round(sure, 1),
            "sql_sonuc": sonuc.get("sql_sonuc"),
            "rag_sonuc": sonuc.get("rag_sonuc"),
            "hata": None,
        }

        # Yalnızca document_query (saf RAG) sonuçlarını önbelleğe al —
        # sql_sonuc None olduğundan JSON'a serileştirme sorunsuz çalışır.
        if sonuc_dict["intent"] == "document_query" and sonuc_dict["sql_sonuc"] is None:
            with _onbellek_kilidi:
                _ONBELLEK[onbellek_anahtari] = sonuc_dict
                _onbellek_kaydet()

        return sonuc_dict
    except Exception as e:
        sure = time.time() - baslangic
        dostane_mesaj = _dostane_hata_mesaji(e)
        logger.error("Soru işlenirken beklenmeyen hata: %s\n%s", e, traceback.format_exc())
        return {
            "soru": soru,
            "basarili": False,
            "intent": None,
            "yanit": dostane_mesaj,
            "sure_sn": round(sure, 1),
            "sql_sonuc": None,
            "rag_sonuc": None,
            "hata": str(e),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _sonucu_yazdir(sonuc: dict) -> None:
    print(f"\n[{sonuc['sure_sn']} sn | intent={sonuc['intent']} | başarılı={sonuc['basarili']}]")
    print(sonuc["yanit"])
    if not sonuc["basarili"]:
        print(f"(Teknik hata detayı: {sonuc['hata']})")


def _cli() -> None:
    if len(sys.argv) > 1:
        soru = " ".join(sys.argv[1:])
        _sonucu_yazdir(soruyu_isle(soru))
        return

    print("İZSU Chatbot — backend CLI testi. Çıkmak için 'q' yazın.")
    while True:
        try:
            soru = input("\nSoru: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if soru.lower() in {"q", "quit", "exit"}:
            break
        if not soru:
            continue
        _sonucu_yazdir(soruyu_isle(soru))


if __name__ == "__main__":
    _cli()
