"""
fiveHand - İşaret Dili ile PC Kontrol
======================================
El hareketleriyle bilgisayarını kontrol et!

İşaretler:
    ☝️  İşaret parmağı  → Mouse hareketi
    🤏 Baş + İşaret    → Sol tıklama
    ✌️  İki parmak      → Sağ tıklama
    ✋  Avuç açık (5)   → Scroll modu (el yukarı/aşağı = scroll)
    ✊  Yumruk          → Çift tıklama
    🤟 Üç parmak       → Ekran görüntüsü al
    🙌 2 el yumruk 3sn  → Programı kapat

Gereksinimler:
    pip install opencv-python mediapipe pyautogui

Yazar: DGNSHN (CBORN)
"""

import cv2
import mediapipe as mp
import pyautogui
import time
import os
import math
from datetime import datetime


# ============================================================
#  AYARLAR
# ============================================================
class Config:
    """Uygulama ayarları"""
    KAMERA_ID = 0
    KAMERA_GENISLIK = 640
    KAMERA_YUKSEKLIK = 480

    # Mouse hassasiyeti (ne kadar büyük = o kadar hızlı)
    MOUSE_HASSASIYET = 1.5

    # Mouse yumuşatma (1.0 = yumuşatma yok, 0.1 = çok yumuşak)
    MOUSE_YUMUSATMA = 0.4

    # Tıklama mesafesi - baş parmak ile işaret parmağı arası (piksel)
    TIKLAMA_MESAFE = 40

    # Tıklamalar arası minimum süre (saniye)
    TIKLAMA_BEKLEME = 0.5

    # Scroll hızı
    SCROLL_HIZ = 3

    # Ekran görüntüsü kayıt klasörü
    SCREENSHOT_KLASOR = os.path.join(os.path.expanduser("~"), "fiveHand_screenshots")

    # Bilgi paneli göster
    BILGI_PANELI = True

    # 10 parmak ile programı kapat (saniye)
    KAPATMA_SURE = 3.0


# ============================================================
#  EL ALGILAYICI
# ============================================================
class ElAlgilayici:
    """MediaPipe ile el algılama ve parmak durumu tespiti"""

    # Parmak uç noktaları (landmark indeksleri)
    PARMAK_UCLARI = [4, 8, 12, 16, 20]  # baş, işaret, orta, yüzük, serçe

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )

    def algila(self, frame):
        """Frame'de elleri algıla ve landmark listesi döndür"""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        sonuc = self.hands.process(rgb)

        if sonuc.multi_hand_landmarks:
            for el in sonuc.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, el, self.mp_hands.HAND_CONNECTIONS)
            return sonuc.multi_hand_landmarks
        return None

    def parmak_durumu(self, landmarks):
        """
        Tek bir elin parmak durumunu döndür.
        Return: [baş, işaret, orta, yüzük, serçe]
        """
        lm = landmarks.landmark if hasattr(landmarks, 'landmark') else landmarks
        durum = []

        # Baş parmak - yatay kontrol (x ekseninde)
        if lm[self.PARMAK_UCLARI[0]].x < lm[self.PARMAK_UCLARI[0] - 1].x:
            durum.append(1)
        else:
            durum.append(0)

        # Diğer 4 parmak - dikey kontrol (y ekseninde)
        for i in range(1, 5):
            uc = self.PARMAK_UCLARI[i]
            eklem = uc - 2
            if lm[uc].y < lm[eklem].y:
                durum.append(1)
            else:
                durum.append(0)

        return durum

    def toplam_parmak(self, el_listesi):
        """Tüm ellerdeki açık parmak sayısını döndür"""
        toplam = 0
        for el in el_listesi:
            durum = self.parmak_durumu(el)
            toplam += sum(durum)
        return toplam

    def mesafe(self, landmarks, p1, p2):
        """İki landmark arası mesafe hesapla"""
        lm = landmarks.landmark if hasattr(landmarks, 'landmark') else landmarks
        x1, y1 = lm[p1].x, lm[p1].y
        x2, y2 = lm[p2].x, lm[p2].y
        return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    def konum_al(self, landmarks, parmak_id, frame_w, frame_h):
        """Parmak ucunun piksel konumunu döndür"""
        lm = landmarks.landmark if hasattr(landmarks, 'landmark') else landmarks
        x = int(lm[parmak_id].x * frame_w)
        y = int(lm[parmak_id].y * frame_h)
        return x, y


# ============================================================
#  İŞARET TANIYICI
# ============================================================
class IsaretTaniyici:
    """Parmak durumlarından işaret tanıma"""

    @staticmethod
    def tani(parmaklar):
        """
        Parmak durumuna göre işaret adı döndür.
        parmaklar: [baş, işaret, orta, yüzük, serçe] - 1=açık, 0=kapalı
        """
        toplam = sum(parmaklar)

        # ✊ Yumruk - hepsi kapalı
        if toplam == 0:
            return "YUMRUK"

        # ☝️ İşaret parmağı - sadece işaret açık
        if parmaklar == [0, 1, 0, 0, 0]:
            return "ISARET"

        # ✌️ İki parmak (barış) - işaret + orta açık
        if parmaklar == [0, 1, 1, 0, 0]:
            return "BARIS"

        # 🤟 Üç parmak - işaret + orta + yüzük açık
        if parmaklar == [0, 1, 1, 1, 0]:
            return "UC_PARMAK"

        # ✋ Avuç açık - hepsi açık
        if toplam == 5:
            return "AVUC_ACIK"

        # 🤏 Baş + işaret (tıklama kontrolü için ayrı handle edilecek)
        if parmaklar[0] == 1 and parmaklar[1] == 1:
            return "TIKLAMA_MODU"

        return "BILINMEYEN"


# ============================================================
#  MOUSE KONTROLCÜ
# ============================================================
class MouseKontrol:
    """PyAutoGUI ile mouse kontrolü"""

    def __init__(self, config):
        self.config = config
        self.ekran_w, self.ekran_h = pyautogui.size()
        self.onceki_x, self.onceki_y = 0, 0
        self.son_tiklama = 0

        # PyAutoGUI güvenlik - köşeye gidince durdur
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

    def mouse_tasi(self, parmak_x, parmak_y, frame_w, frame_h):
        """Parmak konumunu ekran koordinatına çevir ve mouse'u taşı"""
        # Kamera görüntüsünü ekrana eşle
        hedef_x = int(parmak_x / frame_w * self.ekran_w * self.config.MOUSE_HASSASIYET)
        hedef_y = int(parmak_y / frame_h * self.ekran_h * self.config.MOUSE_HASSASIYET)

        # Ekran sınırları içinde tut
        hedef_x = max(0, min(hedef_x, self.ekran_w - 1))
        hedef_y = max(0, min(hedef_y, self.ekran_h - 1))

        # Yumuşatma uygula
        yumusatma = self.config.MOUSE_YUMUSATMA
        yeni_x = self.onceki_x + (hedef_x - self.onceki_x) * yumusatma
        yeni_y = self.onceki_y + (hedef_y - self.onceki_y) * yumusatma

        pyautogui.moveTo(int(yeni_x), int(yeni_y))
        self.onceki_x, self.onceki_y = yeni_x, yeni_y

    def sol_tikla(self):
        """Sol tıklama - cooldown ile"""
        simdi = time.time()
        if simdi - self.son_tiklama > self.config.TIKLAMA_BEKLEME:
            pyautogui.click()
            self.son_tiklama = simdi
            return True
        return False

    def sag_tikla(self):
        """Sağ tıklama - cooldown ile"""
        simdi = time.time()
        if simdi - self.son_tiklama > self.config.TIKLAMA_BEKLEME:
            pyautogui.rightClick()
            self.son_tiklama = simdi
            return True
        return False

    def cift_tikla(self):
        """Çift tıklama - cooldown ile"""
        simdi = time.time()
        if simdi - self.son_tiklama > self.config.TIKLAMA_BEKLEME:
            pyautogui.doubleClick()
            self.son_tiklama = simdi
            return True
        return False

    def scroll(self, miktar):
        """Scroll - pozitif yukarı, negatif aşağı"""
        pyautogui.scroll(miktar)

    def screenshot(self):
        """Ekran görüntüsü al ve kaydet"""
        klasor = self.config.SCREENSHOT_KLASOR
        os.makedirs(klasor, exist_ok=True)

        tarih = datetime.now().strftime("%Y%m%d_%H%M%S")
        dosya = os.path.join(klasor, f"screenshot_{tarih}.png")

        pyautogui.screenshot(dosya)
        return dosya


# ============================================================
#  BİLGİ PANELİ
# ============================================================
class BilgiPaneli:
    """Kamera görüntüsü üzerine bilgi göster"""

    RENKLER = {
        "ISARET": (0, 255, 0),       # yeşil
        "TIKLAMA_MODU": (0, 165, 255),  # turuncu
        "BARIS": (255, 255, 0),       # cyan
        "UC_PARMAK": (255, 0, 255),   # mor
        "AVUC_ACIK": (0, 255, 255),   # sarı
        "YUMRUK": (0, 0, 255),        # kırmızı
        "BILINMEYEN": (128, 128, 128) # gri
    }

    ISARET_ISIMLERI = {
        "ISARET": "Mouse Hareket",
        "TIKLAMA_MODU": "Tiklama Modu",
        "BARIS": "Sag Tiklama",
        "UC_PARMAK": "Screenshot",
        "AVUC_ACIK": "Scroll Modu",
        "YUMRUK": "Cift Tiklama",
        "BILINMEYEN": "---"
    }

    @staticmethod
    def ciz(frame, isaret, parmaklar, fps, bilgi=""):
        """Frame üzerine bilgi paneli çiz"""
        h, w = frame.shape[:2]
        renk = BilgiPaneli.RENKLER.get(isaret, (128, 128, 128))
        isim = BilgiPaneli.ISARET_ISIMLERI.get(isaret, "---")

        # Üst bar - mevcut işaret
        cv2.rectangle(frame, (0, 0), (w, 45), (30, 30, 30), -1)
        cv2.putText(frame, f"Isaret: {isim}", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, renk, 2)

        # FPS
        cv2.putText(frame, f"FPS: {fps}", (w - 120, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Alt bar - parmak durumu
        cv2.rectangle(frame, (0, h - 40), (w, h), (30, 30, 30), -1)
        parmak_str = " ".join(["O" if p else "X" for p in parmaklar])
        cv2.putText(frame, f"Parmaklar: [{parmak_str}]", (10, h - 12),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Ek bilgi
        if bilgi:
            cv2.putText(frame, bilgi, (10, 70),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)

        # Çıkış bilgisi
        cv2.putText(frame, "2 Yumruk = Cikis", (w - 190, h - 12),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        return frame

    @staticmethod
    def kapatma_geri_sayim(frame, kalan):
        """10 parmak kapatma geri sayımını ekranda göster"""
        h, w = frame.shape[:2]

        # Kırmızı yarı saydam overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (w // 4, h // 3), (3 * w // 4, 2 * h // 3), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Geri sayım yazısı
        cv2.putText(frame, f"KAPATILIYOR: {kalan:.1f}s",
                     (w // 4 + 20, h // 2 - 10),
                     cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

        cv2.putText(frame, "Elini ac iptal et!",
                     (w // 4 + 40, h // 2 + 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 2)

        return frame


# ============================================================
#  ANA UYGULAMA
# ============================================================
class FiveHand:
    """Ana uygulama - her şeyi birleştirir"""

    def __init__(self):
        self.config = Config()
        self.el = ElAlgilayici()
        self.isaret = IsaretTaniyici()
        self.mouse = MouseKontrol(self.config)
        self.panel = BilgiPaneli()

        # 10 parmak kapatma sayacı
        self.kapatma_baslangic = None

        # FPS hesaplama
        self.fps_zamani = time.time()
        self.fps = 0

    def baslat(self):
        """Uygulamayı başlat"""
        cap = cv2.VideoCapture(self.config.KAMERA_ID)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.KAMERA_GENISLIK)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.KAMERA_YUKSEKLIK)

        if not cap.isOpened():
            print("HATA: Kamera acilamadi!")
            return

        print("=" * 50)
        print("  fiveHand - Isaret Dili ile PC Kontrol")
        print("=" * 50)
        print("  Isaretler:")
        print("    Isaret parmagi  -> Mouse hareket")
        print("    Bas + Isaret    -> Sol tiklama")
        print("    Iki parmak      -> Sag tiklama")
        print("    Avuc acik (5)   -> Scroll modu")
        print("    Yumruk          -> Cift tiklama")
        print("    Uc parmak       -> Ekran goruntusu")
        print("    2 yumruk 3sn     -> Programi kapat")
        print("  Q = Cikis (yedek)")
        print("=" * 50)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Ayna efekti
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # FPS hesapla
            simdi = time.time()
            self.fps = int(1 / (simdi - self.fps_zamani + 0.001))
            self.fps_zamani = simdi

            # El algıla (artık liste döner)
            el_listesi = self.el.algila(frame)
            bilgi = ""

            if el_listesi:
                el_sayisi = len(el_listesi)
                toplam_parmak = self.el.toplam_parmak(el_listesi)

                # --- 2 YUMRUK KONTROLÜ (2 el, hepsi kapalı) ---
                if el_sayisi == 2 and toplam_parmak <= 2:
                    # 2 yumruk algılandı (0-2 tolerans)
                    if self.kapatma_baslangic is None:
                        self.kapatma_baslangic = time.time()

                    gecen = time.time() - self.kapatma_baslangic
                    kalan = self.config.KAPATMA_SURE - gecen

                    if kalan <= 0:
                        # Süre doldu - kapat
                        cv2.putText(frame, "KAPANIYOR...", (w // 4, h // 2),
                                     cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
                        cv2.imshow("fiveHand - Isaret Dili PC Kontrol", frame)
                        cv2.waitKey(1000)
                        break
                    else:
                        # Geri sayım göster
                        frame = self.panel.kapatma_geri_sayim(frame, kalan)
                        bilgi = f"2 YUMRUK - {kalan:.1f}s"
                else:
                    # 2 yumruk değil - sayacı sıfırla
                    self.kapatma_baslangic = None

                    # --- NORMAL TEK EL KOMUTLARI ---
                    # İlk eli kullan (kontrol eli)
                    ana_el = el_listesi[0]
                    parmaklar = self.el.parmak_durumu(ana_el)
                    isaret_adi = self.isaret.tani(parmaklar)

                    px, py = self.el.konum_al(ana_el, 8, w, h)

                    if isaret_adi == "ISARET":
                        self.mouse.mouse_tasi(px, py, w, h)

                    elif isaret_adi == "TIKLAMA_MODU":
                        mesafe = self.el.mesafe(ana_el, 4, 8)
                        piksel_mesafe = mesafe * w
                        if piksel_mesafe < self.config.TIKLAMA_MESAFE:
                            if self.mouse.sol_tikla():
                                bilgi = "SOL TIKLAMA!"
                        else:
                            self.mouse.mouse_tasi(px, py, w, h)
                            bilgi = f"Mesafe: {int(piksel_mesafe)}"

                    elif isaret_adi == "BARIS":
                        if self.mouse.sag_tikla():
                            bilgi = "SAG TIKLAMA!"

                    elif isaret_adi == "YUMRUK":
                        if self.mouse.cift_tikla():
                            bilgi = "CIFT TIKLAMA!"

                    elif isaret_adi == "UC_PARMAK":
                        dosya = self.mouse.screenshot()
                        bilgi = f"Screenshot: {os.path.basename(dosya)}"

                    # Bilgi paneli
                    if self.config.BILGI_PANELI:
                        frame = self.panel.ciz(frame, isaret_adi, parmaklar, self.fps, bilgi)
            else:
                self.kapatma_baslangic = None
                if self.config.BILGI_PANELI:
                    frame = self.panel.ciz(frame, "BILINMEYEN", [0, 0, 0, 0, 0], self.fps, "El algilanmadi...")

            cv2.imshow("fiveHand - Isaret Dili PC Kontrol", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("\nfiveHand kapatildi. Gorusuruz! ✌️")


# ============================================================
#  ÇALIŞTIR
# ============================================================
if __name__ == "__main__":
    uygulama = FiveHand()
    uygulama.baslat()
