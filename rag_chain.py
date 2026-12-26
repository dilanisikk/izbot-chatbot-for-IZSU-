"""
retrieval/rag_chain.py

Gün 10-11 — Semantik Arama ve RAG Zinciri
Bu revizyon — SADECE sorgulama (query) tarafı LangChain yapısına taşındı.

NEDEN SADECE SORGULAMA TARAFI?
embed_and_upload.py, Qdrant'a "dense"/"sparse" adında NAMED VECTOR'ler ve
BGE-M3'ün kendi lexical_weights formatındaki sparse çıktısıyla upsert
yapıyor. LangChain'in hazır Qdrant entegrasyonu (QdrantVectorStore) farklı
bir koleksiyon şeması/sparse format bekliyor — oraya geçmek mevcut
"documents" koleksiyonunun yeniden index'lenmesini (re-ingest) gerektirir.
Bunu YAPMADIK: embed_and_upload.py'ye ve mevcut Qdrant verisine hiç
dokunulmadı. Bunun yerine, elle yazılmış BGE-M3 + Qdrant RRF hibrit arama
mantığı aynen korunup, LangChain'in BaseRetriever arayüzüne bir adapter
(HibritQdrantRetriever) ile sarmalandı. Böylece geri kalan her şey
(prompt oluşturma, LLM çağrısı, çıktı ayrıştırma) standart bir LangChain
LCEL zinciri (retriever -> prompt -> llm -> parser) olarak yazılabildi.

Akış (değişmedi, sadece uygulanış şekli LangChain'e taşındı):
    soru -> HibritQdrantRetriever (BGE-M3 dense+sparse -> Qdrant RRF -> eşik filtresi)
    -> belgeler boşsa: LLM'e hiç gitmeden "bilgi yok" yanıtı
    -> belgeler doluysa: ChatPromptTemplate -> ChatOllama -> StrOutputParser

Gün 11'den kalan iki davranış aynen korundu:
  1. Eşik 0.50 (RRF skoru ayrık/rank-tabanlı olduğu için, bkz. Gün 11 raporu).
  2. Prompt'taki "kısmi bilgi kuralı" ve "bilmiyorsan kaynak ekleme" talimatı.

embed_and_upload.py ile aynı BGE-M3 modelini, aynı encode() ayarlarıyla,
aynı "dense"/"sparse" named vector isimleriyle ve "documents" koleksiyonunu
kullanır — bu ikisi arasında herhangi bir tutarsızlık olursa arama sonuç
döndürmez ya da anlamsız sonuç döner.

Kullanım (değişmedi):
    from retrieval.rag_chain import soruyu_yanitla
    sonuc = soruyu_yanitla("......?")
"""

from typing import List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector

from config import settings
from logging_config import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Ayarlar — bunlar embed_and_upload.py ile hardcoded eşleşmesi gereken
# teknik detaylar (koleksiyon adı, vector isimleri, top-k), o yüzden
# config.py'ye taşınmadı; Ollama/eşik ayarları settings üzerinden geliyor.
# ---------------------------------------------------------------------------
COLLECTION_NAME = "documents"          # embed_and_upload.py ile aynı
DENSE_VECTOR_NAME = "dense"            # embed_and_upload.py ile aynı
SPARSE_VECTOR_NAME = "sparse"          # embed_and_upload.py ile aynı

TOP_K_RETRIEVE = 3                     # Qdrant'tan çekilecek chunk sayısı
                                        # (performans optimizasyonu: 5'ten 3'e düşürüldü —
                                        # prompt boyutunu küçültüp prefill süresini kısaltmak için;
                                        # asıl süreyi LLM'in "thinking" süreci belirlediğinden
                                        # etkisi küçük ama ücretsiz bir kazanım)

# ---------------------------------------------------------------------------
# Model / istemciler — modül import edilirken bir kere yüklenir (her sorguda değil)
# ---------------------------------------------------------------------------
_bge_model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
_qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def soru_embedle(soru: str):
    """Soruyu, embed_and_upload.py'deki chunk embedding ile AYNI ayarlarla
    dense + sparse embed eder. Ayarlar (fp16, return_colbert_vecs=False)
    ikisinde de birebir aynı olmak zorunda. (Değişmedi.)"""
    cikti = _bge_model.encode(
        [soru],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense_vec = cikti["dense_vecs"][0].tolist()
    lexical_weights = cikti["lexical_weights"][0]
    sparse_vec = SparseVector(
        indices=[int(k) for k in lexical_weights.keys()],
        values=[float(v) for v in lexical_weights.values()],
    )
    return dense_vec, sparse_vec


def qdranttan_ara(dense_vec, sparse_vec, top_k: int = TOP_K_RETRIEVE):
    """Hibrit arama: dense ve sparse aramayı ayrı ayrı prefetch edip RRF
    (Reciprocal Rank Fusion) ile birleştirir. qdrant-client >= 1.10 gerekir.
    (Değişmedi.)"""
    sonuc = _qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vec, using=DENSE_VECTOR_NAME, limit=top_k),
            Prefetch(query=sparse_vec, using=SPARSE_VECTOR_NAME, limit=top_k),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return sonuc.points  # her biri .score ve .payload (dosya_adi, kategori, sayfa_no, metin, ...) içerir


# ---------------------------------------------------------------------------
# YENİ — hibrit aramayı LangChain'in BaseRetriever arayüzüne saran adapter.
# Bu, LCEL zincirinde "retriever | prompt | llm | parser" gibi standart bir
# yapı kullanabilmemizi sağlıyor; Qdrant/BGE-M3 tarafında hiçbir şey değişmedi.
# ---------------------------------------------------------------------------
class HibritQdrantRetriever(BaseRetriever):
    """BGE-M3 (dense+sparse) + Qdrant RRF hibrit aramasını ve eşik filtresini
    LangChain Document listesine çevirir."""

    top_k: int = TOP_K_RETRIEVE
    esik: Optional[float] = None  # None ise settings.rag_score_threshold kullanılır

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        dense_vec, sparse_vec = soru_embedle(query)
        adaylar = qdranttan_ara(dense_vec, sparse_vec, self.top_k)

        esik = settings.rag_score_threshold if self.esik is None else self.esik
        secilenler = [p for p in adaylar if p.score >= esik]
        logger.info("Eşik filtrelemesi: %d/%d chunk kaldı (eşik=%.2f)", len(secilenler), len(adaylar), esik)

        return [
            Document(
                page_content=p.payload["metin"],
                metadata={
                    "dosya_adi": p.payload["dosya_adi"],
                    "sayfa_no": p.payload["sayfa_no"],
                    "kategori": p.payload["kategori"],
                    "score": p.score,
                },
            )
            for p in secilenler
        ]


_retriever = HibritQdrantRetriever()

# ---------------------------------------------------------------------------
# Prompt — metni birebir korundu, yalnızca ChatPromptTemplate'e taşındı.
# ---------------------------------------------------------------------------
_PROMPT = ChatPromptTemplate.from_template(
    """Aşağıda İZSU kurumsal dokümanlarından alınmış bağlam parçaları var.
Yalnızca bu bağlama dayanarak soruyu yanıtla.

ÖNEMLİ — kısmi bilgi kuralı: Bağlamda sorunun TAMAMINI değil de sadece BİR
KISMINI yanıtlayan somut bilgi (rakam, tarih, isim, süreç adımı vb.) varsa,
bu bilgiyi PAYLAŞ ve gerekirse "bağlamda bununla ilgili sadece şu bilgi var,
daha fazla detay yok" diye belirt. "Bilmiyorum" deme hakkını yalnızca bağlamda
soruyla GERÇEKTEN İLGİLİ hiçbir somut bilgi yoksa kullan — bağlam soruyla
dolaylı da olsa ilgiliyse ve içinde kullanılabilir bir veri varsa, o veriyi
uydurmadan aktarmak, tamamen reddetmekten HER ZAMAN daha doğrudur.

Hiçbir ilgili bilgi yoksa SADECE şunu yaz: "Bu konuda elimde yeterli bilgi yok."
— bu durumda KAYNAK EKLEME, çünkü kullanmadığın bir kaynağı belirtmek yanıltıcıdır.

Bağlamda kullanılabilir bilgi VARSA, yanıtının sonuna kullandığın kaynak(lar)ı
"Kaynak: <dosya adı>, sayfa <no>" formatında ekle. Bağlamda olmayan hiçbir
bilgi uydurma — yalnızca gördüğün metni aktar/özetle.

--- BAĞLAM ---
{baglam}
--- BAĞLAM SONU ---

/no_think

Soru: {soru}
Yanıt:"""
)

# base_url/keep_alive/timeout ayarları, Gün 12-13'te text_to_sql.py ve
# result_formatter.py'de kurulan ChatOllama örnekleriyle birebir aynı.
_llm = ChatOllama(
    model=settings.ollama_model,
    base_url=settings.ollama_base_url,
    keep_alive=settings.ollama_keep_alive,
    timeout=settings.ollama_timeout_sn,
)


def _belgeleri_baglama_cevir(belgeler: List[Document]) -> str:
    """Retriever'dan dönen Document listesini, eski prompt_olustur()'daki
    "[Kaynak N — dosya, sayfa, kategori]\\nmetin" formatına birebir çevirir."""
    parcalar = []
    for i, d in enumerate(belgeler, start=1):
        sayfa = d.metadata["sayfa_no"] if d.metadata["sayfa_no"] is not None else "-"
        parcalar.append(
            f"[Kaynak {i} — {d.metadata['dosya_adi']}, sayfa {sayfa}, kategori: {d.metadata['kategori']}]\n{d.page_content}"
        )
    return "\n\n".join(parcalar)


def _prompt_girdisine_cevir(x: dict) -> dict:
    return {"soru": x["soru"], "baglam": _belgeleri_baglama_cevir(x["belgeler"])}


# Belgeler boşsa LLM'e HİÇ gitmiyoruz (eski davranış korunuyor — Gün 15'te
# not edilen gereksiz LLM çağrısı / süre israfını önleme mantığıyla aynı).
_bos_durumda_yanit = RunnableLambda(lambda _: "Bu konuda elimde yeterli bilgi yok.")
_llm_ile_yanit_uret = RunnableLambda(_prompt_girdisine_cevir) | _PROMPT | _llm | StrOutputParser()


def _belgeler_bos_mu(x: dict) -> bool:
    return len(x["belgeler"]) == 0


# ---------------------------------------------------------------------------
# LCEL RAG zinciri: retriever -> (koşullu) prompt -> llm -> parser
# ---------------------------------------------------------------------------
_rag_zinciri = RunnablePassthrough.assign(
    belgeler=(lambda x: x["soru"]) | _retriever
) | RunnablePassthrough.assign(
    yanit=lambda x: (_bos_durumda_yanit if _belgeler_bos_mu(x) else _llm_ile_yanit_uret).invoke(x)
)


def soruyu_yanitla(soru: str) -> dict:
    """
    Router (Gün 14) tarafından çağrılacak ana giriş noktası. İMZASI VE DÖNÜŞ
    FORMATI DEĞİŞMEDİ, böylece intent_router.py / orchestrator.py hiçbir
    değişiklik gerektirmiyor.
    Dönen dict: {"yanit": str, "kaynaklar": list[dict], "kullanilan_chunk_sayisi": int}
    """
    sonuc = _rag_zinciri.invoke({"soru": soru})
    belgeler: List[Document] = sonuc["belgeler"]

    kaynaklar = [
        {
            "dosya_adi": d.metadata["dosya_adi"],
            "sayfa_no": d.metadata["sayfa_no"],
            "kategori": d.metadata["kategori"],
            "score": d.metadata["score"],
        }
        for d in belgeler
    ]

    return {
        "yanit": sonuc["yanit"],
        "kaynaklar": kaynaklar,
        "kullanilan_chunk_sayisi": len(belgeler),
    }


if __name__ == "__main__":
    soru = "laboratuvar işlemleri nelerdir?"
    sonuc = soruyu_yanitla(soru)
    print(sonuc["yanit"])
    print("\nKaynaklar:")
    for k in sonuc["kaynaklar"]:
        print(f"  - {k['dosya_adi']} (sayfa {k['sayfa_no']}, skor {k['score']:.3f})")