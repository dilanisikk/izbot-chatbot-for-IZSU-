-- ============================================================
-- İZSU Kurum İçi Akıllı Destek Chatbot — Hibrit RAG Uygulaması
-- Gün 4: PostgreSQL Şema Tasarımı ve Kurulumu
-- Veritabanı: izsu_db
-- Şema, güncellenmiş ER diyagramına göre düzenlenmiştir
-- (musteriler, adresler, su_tuketimi, faturalar)
-- ============================================================

-- Var olan tabloları temiz bir kurulum için kaldırmak istenilirse
-- (DİKKAT: veri kaybına yol açar, sadece geliştirme ortamında kullanılmalı)
-- DROP TABLE IF EXISTS faturalar CASCADE;
-- DROP TABLE IF EXISTS su_tuketimi CASCADE;
-- DROP TABLE IF EXISTS adresler CASCADE;
-- DROP TABLE IF EXISTS musteriler CASCADE;

-- ------------------------------------------------------------
-- 1. musteriler
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS musteriler (
    musteri_id      SERIAL PRIMARY KEY,
    ad              VARCHAR(50) NOT NULL,
    soyad           VARCHAR(50) NOT NULL,
    tc_no           VARCHAR(11) UNIQUE,     
    abonelik_no     VARCHAR(20) UNIQUE NOT NULL,
    sayac_no        VARCHAR(20) UNIQUE,
    kayit_tarihi    DATE NOT NULL DEFAULT CURRENT_DATE
);

-- ------------------------------------------------------------
-- 2. adresler  (musteriler ile 1-N)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS adresler (
    adres_id        SERIAL PRIMARY KEY,
    musteri_id      INT NOT NULL REFERENCES musteriler(musteri_id) ON DELETE CASCADE,
    il              VARCHAR(50) NOT NULL,
    ilce            VARCHAR(50) NOT NULL,
    mahalle         VARCHAR(100) NOT NULL,
    sokak_cadde     VARCHAR(150) NOT NULL,
    bina_no         VARCHAR(10) NOT NULL,
    daire_no        VARCHAR(10) NOT NULL,
    posta_kodu      VARCHAR(10) NOT NULL
);

-- ------------------------------------------------------------
-- 3. su_tuketimi  (musteriler ile 1-N)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS su_tuketimi (
    tuketim_id      SERIAL PRIMARY KEY,
    musteri_id      INT NOT NULL REFERENCES musteriler(musteri_id) ON DELETE CASCADE,
    ilk_endeks      NUMERIC(12,2) NOT NULL,
    son_endeks      NUMERIC(12,2) NOT NULL,
    tuketim_m3      NUMERIC(10,2) NOT NULL CHECK (tuketim_m3 >= 0),
    okuma_tarihi    DATE NOT NULL,
    CHECK (son_endeks >= ilk_endeks)
);

-- ------------------------------------------------------------
-- 4. faturalar  (musteriler ile 1-N, su_tuketimi ile 1-N)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS faturalar (
    fatura_id           SERIAL PRIMARY KEY,
    musteri_id          INT NOT NULL REFERENCES musteriler(musteri_id) ON DELETE CASCADE,
    tuketim_id          INT NOT NULL REFERENCES su_tuketimi(tuketim_id) ON DELETE CASCADE,
    donem               DATE NOT NULL,
    tuketim_m3          NUMERIC(10,2) NOT NULL,
    tutar               NUMERIC(10,2) NOT NULL,
    son_odeme_tarihi    DATE NOT NULL,
    odendi_mi           BOOLEAN NOT NULL DEFAULT FALSE
);

-- ------------------------------------------------------------
-- İndeksler
-- Text-to-SQL motoru (Gün 12-13) ad/soyad ve dönem bazlı
-- filtrelerle sıkça sorgu üreteceği için önceden ekleniyor.
-- ------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_musteriler_ad_soyad   ON musteriler (ad, soyad);

CREATE INDEX IF NOT EXISTS idx_adresler_musteri      ON adresler (musteri_id);

CREATE INDEX IF NOT EXISTS idx_su_tuketimi_musteri   ON su_tuketimi (musteri_id);
CREATE INDEX IF NOT EXISTS idx_su_tuketimi_okuma     ON su_tuketimi (okuma_tarihi);

CREATE INDEX IF NOT EXISTS idx_faturalar_musteri     ON faturalar (musteri_id);
CREATE INDEX IF NOT EXISTS idx_faturalar_tuketim     ON faturalar (tuketim_id);
CREATE INDEX IF NOT EXISTS idx_faturalar_donem       ON faturalar (donem);
CREATE INDEX IF NOT EXISTS idx_faturalar_odendi      ON faturalar (odendi_mi);
