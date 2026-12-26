"""
app.py — İzbot Streamlit giriş noktası.

Gün 16 — Temel Arayüz (Streamlit Sohbet Ekranı)
Gün 17 — Gelişmiş Arayüz Özellikleri
Gün 18 — Uçtan Uca Entegrasyon ve Kalite Kontrol
+ Görsel iyileştirme geçişi (fontlar, kavisli ayıraç, hata/boş sonuç
  vurgulama, genel "premium" görünüm)

NOT: Gün 3'teki iskelet halini burada değiştirdik — o zamana kadar bu dosya
yalnızca config/logging altyapısını gösteren minimal bir yer tutucuydu.
Şimdi orchestrator.py (Gün 15) üzerine kurulu, tam çalışan sohbet arayüzü.

Bu dosya, Gün 15'te yazılan orchestrator.py'nin (soruyu_isle fonksiyonu)
üzerine bir sohbet arayüzü katmanı ekler. Arayüz backend'in nasıl çalıştığını
(router, SQL motoru, RAG zinciri) hiç bilmiyor — sadece bir soru string'i
gönderip bir yanıt dict'i alıyor. Bu ayrım sayesinde backend tarafında
yapılan hiçbir değişiklik arayüz kodunu bozmuyor.

Gün 16 — temel bileşenler:
    - st.session_state: sohbet geçmişinin tarayıcı oturumu boyunca korunması.
    - st.chat_message(role) / st.chat_input(): sohbet balonları + yazma kutusu.

Gün 17 — gelişmiş özellikler:
    1) SQL sonuçları için tablo/grafik (st.dataframe / st.bar_chart / st.line_chart).
    2) RAG kaynak referansları (expander içinde).
    3) Motor etiketi (SQL/RAG/Hibrit) — şeffaflık için.

Gün 18 — kalite kontrol (bu geçişte eklendi):
    - orchestrator "basarili": False döndürdüğünde (Ollama/DB/Qdrant'a
      ulaşılamaması gibi altyapı hataları), yanıt artık düz metin değil,
      st.error() ile görsel olarak ayrışan bir uyarı kutusunda gösteriliyor.
    - SQL sonucu boş bir tablo döndürdüğünde (0 satır), boş bir st.dataframe
      göstermek yerine st.info() ile "kayıt bulunamadı" mesajı veriliyor.
    Bu ayrım önemli: biri gerçek bir ÇÖKME/bağlantı sorunu (dikkat çekmeli),
    diğeri sistemin doğru çalışıp "veri yok" sonucuna varması (nötr,
    endişe verici değil) — ikisini aynı görünümde göstermek kullanıcıyı
    yanıltır.

Görsel geçiş notları:
    - Kavisli ayıraç (mascot | sohbet arasındaki eğri çizgi) artık
      st.components.v1.html() ile TEK, bağımsız bir iframe içinde render
      ediliyor. Önceki st.markdown tabanlı deneme, Streamlit'in her
      st.markdown() çağrısını ayrı bir HTML parçası olarak render etmesi
      yüzünden (position:relative ebeveyn hiç oluşmuyordu) görünmüyordu.
      iframe yaklaşımı Streamlit sürümünden bağımsız çalışıyor.
    - Başlıklarda "Cormorant Garamond" (zarif, doğa temalı bir serif font),
      gövde metinlerinde "Times New Roman" kullanılıyor.
    - Sağ panel (sohbet) arka planı: proje kök dizinine "arkaplan.jpg" olarak
      bir görsel koyarsan otomatik uygulanır (yoksa sessizce atlanır).
    - Sekme ikonu (page_icon), dosya yolunu Streamlit'e bırakmak yerine PIL
      ile doğrudan açılıp veriliyor — aksi halde script farklı bir dizinden
      başlatılırsa Streamlit'in varsayılan (kırmızı/turuncu) ikonuna
      düşülüyordu.

Çalıştırma:
    streamlit run app.py
"""

import base64
from pathlib import Path

import streamlit as st
from PIL import Image

from orchestrator import soruyu_isle
from sql_engine.result_formatter import grafik_onerisi

# ---------------------------------------------------------------------------
# Sabitler / varlıklar
# ---------------------------------------------------------------------------
IZBOT_LOGO = "assets/izbot_logo.png"   # Krita'da çizilen, transparan PNG.
ARKAPLAN_JPG = "arkaplan.jpg"          # Kök dizine koyulacak, opsiyonel.

# NOT (sekme ikonu kırmızı çıkıyordu): page_icon'a doğrudan bir dosya yolu
# (string) verildiğinde, Streamlit bu yolu ÇALIŞTIĞI dizine göre çözmeye
# çalışıyor — script başka bir dizinden başlatılırsa (örn. IDE "run" butonu,
# farklı bir cwd) dosya bulunamıyor ve Streamlit kendi VARSAYILAN ikonuna
# (kırmızı/turuncu) düşüyor. Bunu kesin çözmek için dosyayı burada PIL ile
# doğrudan açıp bir Image nesnesi olarak veriyoruz — yol çözümlemesi
# Streamlit'e değil, doğrudan bize kalıyor. Dosya hiç bulunamazsa emoji
# ikona (💧) düşüyoruz, yine de kırmızıya düşmüyor.
try:
    _sekme_ikonu = Image.open(IZBOT_LOGO)
except (FileNotFoundError, OSError):
    _sekme_ikonu = "💧"

_MOTOR_ETIKETLERI = {
    "structured_query": "🔧 Veritabanı (SQL)",
    "document_query": "📄 Doküman Arama (RAG)",
    "hybrid_query": "🔀 Hibrit (SQL + RAG)",
}


def _base64_kodla(dosya_yolu: str) -> str | None:
    """Bir görseli base64 metnine çevirir; HTML/CSS içine data-URI olarak
    gömmek için kullanılıyor (Streamlit, proje klasöründeki rastgele
    dosyaları doğrudan bir URL olarak sunmuyor). Dosya yoksa None döner,
    çağıran taraf buna göre (arka planı hiç uygulamadan) devam eder."""
    yol = Path(dosya_yolu)
    if not yol.is_file():
        return None
    return base64.b64encode(yol.read_bytes()).decode("utf-8")


st.set_page_config(page_title="İZSU Kurum İçi Destek Chatbot", page_icon=_sekme_ikonu, layout="wide")

# ---------------------------------------------------------------------------
# Genel stil: fontlar, üst boşluk, rozet/başlık görünümü, sohbet balonlarının
# hafif kart görünümü. Tek bir st.markdown() çağrısında, tek <style> bloğu
# olarak tanımlanıyor.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Times New Roman', Times, serif;
        }

        .block-container {
            padding-top: 1.5rem !important;
            max-width: 1200px;
        }

        .izbot-rozet {
            display: inline-block;
            font-family: 'Cormorant Garamond', serif;
            border: 1.5px solid #16324f;
            border-radius: 999px;
            padding: 3px 22px;
            font-size: 0.95rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: #16324f;
            margin-bottom: 0.5rem;
        }
        .izbot-baslik {
            font-family: 'Cormorant Garamond', serif;
            font-size: 2.5rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            color: #16324f;
            margin: 0 0 0.5rem 0;
            padding-bottom: 0.6rem;
            border-bottom: 1.5px solid #16324f;
        }

        /* Sohbet balonlarına hafif kart görünümü — köşeler yuvarlatılmış,
           ince gölge, biraz iç boşluk. Kullanıcı ve asistan mesajlarını
           görsel olarak biraz daha ayırmak için arka plan tonu farklı. */
        div[data-testid="stChatMessage"] {
            border-radius: 16px;
            padding: 0.4rem 0.6rem;
            margin-bottom: 0.4rem;
            box-shadow: 0 1px 4px rgba(22, 50, 79, 0.08);
        }

        div[class*="st-key-sohbet-panel"] {
            border-radius: 18px;
            padding: 1.2rem;
        }

        /* Streamlit'in varsayılan st.error() rengi kırmızı/pembe — marka
           renklerimizle (lacivert/mavi) uyuşmadığı için, tüm "error" tipi
           uyarı kutularını açık mavi bir tona çeviriyoruz. st.info() zaten
           mavi olduğu için ona dokunmuyoruz. */
        div[data-testid="stAlert"] {
            background-color: #eaf3fb !important;
            color: #16324f !important;
        }
        div[data-testid="stAlert"] * {
            color: #16324f !important;
            fill: #2f7dc4 !important;
        }
    </style>
    <span class="izbot-rozet">İzbot</span>
    <div class="izbot-baslik">💧 İZSU Kurum İçi Akıllı Destek Chatbot</div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Maskot + kavisli ayıraç + "Soru sorun" rozeti — TEK bir
# st.components.v1.html() iframe'i içinde, kendi kapalı HTML belgesi olarak
# render ediliyor (bkz. dosya başındaki not: neden iframe kullanıldığı).
# ---------------------------------------------------------------------------
_IFRAME_YUKSEKLIK = 420  # önceki 300px değeri logoyu alttan kesiyordu, büyütüldü.

_logo_b64 = _base64_kodla(IZBOT_LOGO)
_logo_img_etiketi = (
    f'<img src="data:image/png;base64,{_logo_b64}" style="max-height:85%; max-width:80%; object-fit:contain;" />'
    if _logo_b64
    else '<div style="color:#999; font-family:Times New Roman, Times, serif;">izbot_logo.png bulunamadı — assets/ klasörüne koy.</div>'
)

st.components.v1.html(
    f"""
    <div style="position:relative; display:flex; align-items:center;
                font-family: 'Times New Roman', Times, serif; height:{_IFRAME_YUKSEKLIK - 20}px;">
        <div style="flex:1; height:100%; display:flex; align-items:center; justify-content:center;">
            {_logo_img_etiketi}
        </div>

        <svg style="position:absolute; top:0; left:33%; width:60px; height:100%; z-index:1;"
             viewBox="0 0 60 400" preserveAspectRatio="none">
            <path d="M 60 0 C 10 110, 10 290, 60 400" fill="none" stroke="#16324f" stroke-width="2.5"/>
        </svg>

        <div style="flex:2; display:flex; justify-content:flex-start; padding-left:40px;">
            <span style="display:inline-block; font-family:'Cormorant Garamond', serif; font-weight:600;
                         border:1.5px solid #16324f; border-radius:999px; padding:3px 22px;
                         font-size:1rem; color:#16324f;">
                🔍 Soru sorun
            </span>
        </div>
    </div>
    """,
    height=_IFRAME_YUKSEKLIK,
)

# ---------------------------------------------------------------------------
# Gerçek (etkileşimli) sohbet alanı — chat_message/chat_input gibi native
# Streamlit bileşenleri bir iframe içine konamıyor, o yüzden dekoratif
# satırdan SONRA, normal Streamlit alanında devam ediyor. Sol tarafta
# yukarıdaki maskotla hizalanan boş bir sütun bırakılıyor, sağ taraf
# (col_sohbet) gerçek sohbet arayüzünü taşıyor; arkaplan.jpg varsa buraya
# arka plan olarak uygulanıyor.
# ---------------------------------------------------------------------------
_arkaplan_b64 = _base64_kodla(ARKAPLAN_JPG)
if _arkaplan_b64:
    st.markdown(
        f"""
        <style>
        div[class*="st-key-sohbet-panel"] {{
            background-image: linear-gradient(rgba(255,255,255,0.88), rgba(255,255,255,0.88)),
                               url("data:image/jpeg;base64,{_arkaplan_b64}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
# NOT: arkaplan.jpg kök dizine henüz konmadıysa bu blok atlanıyor, hata
# vermiyor. Yarı saydam beyaz katman (linear-gradient), arka plan görseli
# üstündeki metnin okunabilir kalması için eklendi — istersen opaklığı
# (0.88) değiştirerek görseli daha belirgin/soluk yapabiliriz.

col_bos, col_sohbet_disi = st.columns([1, 2], gap="large")
with col_sohbet_disi:
    col_sohbet = st.container(key="sohbet-panel")

# ---------------------------------------------------------------------------
# Sohbet geçmişi — session_state içinde tutuluyor ki sayfa her yeniden
# çalıştığında (her yeni mesajda) önceki mesajlar kaybolmasın.
# ---------------------------------------------------------------------------
if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = []  # her eleman: {"role": ..., "content": ..., "meta": dict|None}


def _sonuctan_meta_cikar(sonuc: dict) -> dict:
    """orchestrator.soruyu_isle()'ın döndürdüğü ham sonuçtan, arayüzün
    ihtiyaç duyduğu ekstra parçaları (SQL tablosu, grafik önerisi, RAG
    kaynakları, başarı durumu) çıkarır. Hem canlı yanıt gösterilirken hem de
    geçmiş mesajlar tekrar çizilirken aynı şekilde kullanılıyor."""
    meta = {
        "intent": sonuc.get("intent"),
        "sure_sn": sonuc.get("sure_sn"),
        "basarili": sonuc.get("basarili", True),
        "sql_df": None,
        "sql_sorgu": None,
        "grafik": None,
        "kaynaklar": None,
    }

    sql_sonuc = sonuc.get("sql_sonuc")
    if sql_sonuc and sql_sonuc.get("sonuc") is not None and not sql_sonuc.get("hata"):
        df = sql_sonuc["sonuc"]
        meta["sql_df"] = df
        meta["sql_sorgu"] = sql_sonuc.get("sql")
        meta["grafik"] = grafik_onerisi(df)

    rag_sonuc = sonuc.get("rag_sonuc")
    if rag_sonuc and rag_sonuc.get("kaynaklar"):
        meta["kaynaklar"] = rag_sonuc["kaynaklar"]

    return meta


def _mesaji_ciz(icerik: str, meta: dict | None) -> None:
    """Bir asistan mesajını (metin + varsa motor etiketi + SQL tablosu/grafiği
    + RAG kaynakları) ekrana basar. Hem yeni gelen yanıt hem de geçmişten
    tekrar çizilen eski mesajlar için kullanılıyor.

    Gün 18 kalite kontrolü: meta["basarili"] False ise (orchestrator bir
    altyapı hatası yakaladıysa — Ollama/DB/Qdrant'a ulaşılamaması gibi),
    yanıt düz metin yerine st.error() ile gösteriliyor. Bu, kullanıcının
    "sistem çöktü" ile "sistem çalıştı ama veri/bilgi yok" durumlarını
    birbirine karıştırmamasını sağlıyor."""
    basarili = (meta or {}).get("basarili", True)
    if not basarili:
        st.error(icerik)
    else:
        st.markdown(icerik)

    if not meta:
        return

    # 3) Motor etiketi (şeffaflık için)
    etiket = _MOTOR_ETIKETLERI.get(meta.get("intent"))
    if etiket:
        st.caption(f"{etiket} · süre: {meta.get('sure_sn')} sn")

    # 1) SQL sonuçları için tablo/grafik
    if meta.get("sql_df") is not None:
        df = meta["sql_df"]
        with st.expander("📊 Veritabanı sorgu sonucu", expanded=False):
            if meta.get("sql_sorgu"):
                st.code(meta["sql_sorgu"], language="sql")

            if df.empty:
                # Gün 18: boş sonuç, bir hata DEĞİL — sistem doğru çalıştı,
                # sadece kayıt yok. Nötr bir bilgi kutusu yeterli.
                st.info("Sorgu sonucu boş — hiçbir kayıt bulunamadı.")
            else:
                st.dataframe(df, use_container_width=True)
                grafik = meta.get("grafik") or {"tip": "tablo"}
                if grafik["tip"] == "bar" and grafik.get("x") and grafik.get("y"):
                    st.bar_chart(df, x=grafik["x"], y=grafik["y"])
                elif grafik["tip"] == "line" and grafik.get("x") and grafik.get("y"):
                    st.line_chart(df, x=grafik["x"], y=grafik["y"])
                # "tablo" öneriliyorsa ek bir grafik çizilmiyor, yukarıdaki
                # st.dataframe zaten yeterli (bkz. grafik_onerisi).

    # 2) RAG kaynak referansları
    if meta.get("kaynaklar"):
        with st.expander("📚 Kullanılan kaynaklar", expanded=False):
            for k in meta["kaynaklar"]:
                st.markdown(
                    f"- **{k['dosya_adi']}** (sayfa {k['sayfa_no']}, kategori: {k['kategori']}, "
                    f"skor: {k['score']:.3f})"
                )


with col_sohbet:
    # -----------------------------------------------------------------------
    # Geçmiş mesajları ekrana bas (script her tetiklendiğinde baştan çiziliyor).
    # -----------------------------------------------------------------------
    for mesaj in st.session_state.mesajlar:
        avatar = IZBOT_LOGO if mesaj["role"] == "assistant" else None
        with st.chat_message(mesaj["role"], avatar=avatar):
            if mesaj["role"] == "assistant":
                _mesaji_ciz(mesaj["content"], mesaj.get("meta"))
            else:
                st.markdown(mesaj["content"])

    # -----------------------------------------------------------------------
    # Yeni soru girişi — st.chat_input burada bir sütun/container içinde
    # çağrıldığı için, sayfanın tamamının değil, yalnızca bu alanın altına
    # sabitlenir (Streamlit'in yakın sürümlerinde desteklenen bir davranış).
    # -----------------------------------------------------------------------
    yeni_soru = st.chat_input("Sorunuzu yazın...")

    if yeni_soru:
        # 1) Kullanıcı mesajını geçmişe ekle ve hemen ekrana bas.
        st.session_state.mesajlar.append({"role": "user", "content": yeni_soru, "meta": None})
        with st.chat_message("user"):
            st.markdown(yeni_soru)

        # 2) Backend'i çağır (uzun sürebilir, spinner ile bekleme durumu belirtiliyor).
        with st.chat_message("assistant", avatar=IZBOT_LOGO):
            with st.spinner("Yanıt hazırlanıyor (model düşünme modunda olduğu için birkaç dakika sürebilir)..."):
                sonuc = soruyu_isle(yeni_soru)
            meta = _sonuctan_meta_cikar(sonuc)
            _mesaji_ciz(sonuc["yanit"], meta)

        # 3) Asistan yanıtını da geçmişe ekle (bir sonraki script çalışmasında gösterilsin).
        st.session_state.mesajlar.append({"role": "assistant", "content": sonuc["yanit"], "meta": meta})
