import csv
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def kutu_kusur_analizi(
    kare: np.ndarray,
    kutu_xyxy: tuple[int, int, int, int],
    alan_ortalamasi: float | None,
) -> tuple[bool, list[str]]:
    """
    OpenCV goruntu isleme ile kutu icinde yuzey lekesi/renk sapmasi
    ve boyut/form sapmasini kontrol eder.
    """
    h, w = kare.shape[:2]
    x1 = max(0, min(w - 1, kutu_xyxy[0]))
    y1 = max(0, min(h - 1, kutu_xyxy[1]))
    x2 = max(0, min(w, kutu_xyxy[2]))
    y2 = max(0, min(h, kutu_xyxy[3]))

    if x2 <= x1 or y2 <= y1:
        return False, []

    kusurlar: list[str] = []
    alan = float((x2 - x1) * (y2 - y1))

    # 1) Boyut / form sapmasi kontrolu (hattaki ortalama alana gore)
    if alan_ortalamasi is not None and alan_ortalamasi > 0:
        oran = alan / alan_ortalamasi
        if oran < 0.65 or oran > 1.45:
            kusurlar.append(f"BoyutSapmasi({oran:.2f}x)")

    # 2) Yuzey / renk anomalisi (ic bolgenin %15 icinden ornek alip koyu/farkli leke arar)
    roi = kare[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    if rh >= 12 and rw >= 12:
        mx = max(1, int(rw * 0.15))
        my = max(1, int(rh * 0.15))
        ic_roi = roi[my : rh - my, mx : rw - mx]
        if ic_roi.size > 0:
            hsv = cv2.cvtColor(ic_roi, cv2.COLOR_BGR2HSV)
            med_h, med_s, med_v = np.median(hsv.reshape(-1, 3), axis=0)

            h_fark = np.abs(hsv[:, :, 0].astype(np.float32) - float(med_h))
            h_fark = np.minimum(h_fark, 180.0 - h_fark)
            s_fark = np.abs(hsv[:, :, 1].astype(np.float32) - float(med_s))
            v_fark = np.abs(hsv[:, :, 2].astype(np.float32) - float(med_v))

            koyu_leke = hsv[:, :, 2] < max(45.0, float(med_v) * 0.45)
            renk_bozulma = (h_fark > 22.0) & (s_fark > 35.0) & (v_fark > 25.0)
            kusurlu_piksel = koyu_leke | renk_bozulma

            kusur_orani = float(np.mean(kusurlu_piksel))
            if kusur_orani >= 0.08:
                kusurlar.append(f"YuzeyKusuru(%{kusur_orani * 100:.0f})")

    return (len(kusurlar) > 0), kusurlar


def videoyu_isle(
    video_yolu: str,
    model_adi: str = "yolo11n.pt",
    guven_esigi: float = 0.45,
    kayit_araligi_sn: float = 1.0,
    min_kare_onay: int = 3,
    cizgi_orani: float = 0.50,
) -> None:
    yol = Path(video_yolu)
    if not yol.exists():
        print(f"Hata: Video dosyasi bulunamadi -> {yol.resolve()}")
        return

    cikti_klasoru = Path("defects")
    cikti_klasoru.mkdir(parents=True, exist_ok=True)
    log_dosyasi = cikti_klasoru / "tespit_log.csv"
    ozet_dosyasi = cikti_klasoru / "rapor_ozeti.txt"

    with log_dosyasi.open("w", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)
        yazici.writerow(
            ["zaman", "kare", "nesne_id", "sinif", "durum", "kusur_detay", "skor", "gorsel_yolu"]
        )

    print(f"Model yukleniyor: {model_adi}")
    model = YOLO(model_adi)

    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        print("Hata: Video akisi acilamadi.")
        return

    genislik = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    cizgi_x = int(genislik * cizgi_orani)

    onceki_zaman = time.time()
    son_kayit_zamani = 0.0
    kare_sayaci = 0
    kayit_sayaci = 0
    toplam_kare_tespiti = 0

    id_gorulen_kare = defaultdict(int)
    id_onceki_x: dict[int, float] = {}
    id_sayildi: set[int] = set()
    id_kusurlu: dict[int, bool] = {}
    id_kusur_sebep: dict[int, list[str]] = {}
    id_kanit_kaydedildi: set[int] = set()
    alan_gecmisi: list[float] = []

    net_gecen_toplam = 0
    net_saglam = 0
    net_kusurlu = 0
    sinif_net_sayac = defaultdict(int)
    sinif_kusurlu_sayac = defaultdict(int)
    sinif_kare_sayac = defaultdict(int)
    sinif_skor_toplam = defaultdict(float)

    print("Hat sayim ve kusur analizi aktif. Cikmak icin pencere acikken 'q' tusuna bas.")

    with log_dosyasi.open("a", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)

        while True:
            ok, kare = cap.read()
            if not ok:
                print("Video sona erdi veya okunamadi.")
                break

            kare_sayaci += 1
            simdi = time.time()
            gecen_sure = simdi - onceki_zaman
            fps = (1.0 / gecen_sure) if gecen_sure > 0 else 0.0
            onceki_zaman = simdi

            cv2.line(kare, (cizgi_x, 0), (cizgi_x, kare.shape[0]), (255, 200, 0), 2)

            sonuclar = model.track(kare, persist=True, conf=guven_esigi, verbose=False)
            alan_ort = float(np.mean(alan_gecmisi[-60:])) if alan_gecmisi else None

            for sonuc in sonuclar:
                if sonuc.boxes is None:
                    continue

                idler = (
                    sonuc.boxes.id.int().tolist()
                    if sonuc.boxes.id is not None
                    else [None] * len(sonuc.boxes)
                )

                for kutu, nesne_id in zip(sonuc.boxes, idler):
                    toplam_kare_tespiti += 1

                    x1, y1, x2, y2 = map(int, kutu.xyxy[0].tolist())
                    skor = float(kutu.conf[0])
                    sinif_id = int(kutu.cls[0])
                    sinif_adi = model.names.get(sinif_id, str(sinif_id))

                    sinif_kare_sayac[sinif_adi] += 1
                    sinif_skor_toplam[sinif_adi] += skor

                    alan = float(max(1, (x2 - x1) * (y2 - y1)))
                    merkez_x = (x1 + x2) / 2.0

                    kusurlu_mu, kusur_listesi = kutu_kusur_analizi(kare, (x1, y1, x2, y2), alan_ort)

                    if nesne_id is not None:
                        id_gorulen_kare[nesne_id] += 1

                        if kusurlu_mu:
                            id_kusurlu[nesne_id] = True
                            eski = id_kusur_sebep.get(nesne_id, [])
                            for sebep in kusur_listesi:
                                if sebep not in eski:
                                    eski.append(sebep)
                            id_kusur_sebep[nesne_id] = eski
                        elif nesne_id not in id_kusurlu:
                            id_kusurlu[nesne_id] = False
                            id_kusur_sebep[nesne_id] = []

                        if not id_kusurlu[nesne_id]:
                            alan_gecmisi.append(alan)

                        onceki_x = id_onceki_x.get(nesne_id)
                        id_onceki_x[nesne_id] = merkez_x

                        cizgi_gecti = False
                        if onceki_x is not None and id_gorulen_kare[nesne_id] >= min_kare_onay:
                            if (onceki_x < cizgi_x <= merkez_x) or (onceki_x > cizgi_x >= merkez_x):
                                cizgi_gecti = True

                        if cizgi_gecti and nesne_id not in id_sayildi:
                            id_sayildi.add(nesne_id)
                            net_gecen_toplam += 1
                            sinif_net_sayac[sinif_adi] += 1
                            if id_kusurlu[nesne_id]:
                                net_kusurlu += 1
                                sinif_kusurlu_sayac[sinif_adi] += 1
                            else:
                                net_saglam += 1

                    aktif_kusurlu = id_kusurlu.get(nesne_id, kusurlu_mu) if nesne_id is not None else kusurlu_mu
                    aktif_sebepler = id_kusur_sebep.get(nesne_id, kusur_listesi) if nesne_id is not None else kusur_listesi

                    renk = (0, 0, 255) if aktif_kusurlu else (0, 220, 0)
                    durum_etiket = "KUSURLU" if aktif_kusurlu else "SAGLAM"
                    id_metni = f"#{nesne_id} " if nesne_id is not None else ""
                    sebep_ek = f" [{', '.join(aktif_sebepler)}]" if aktif_kusurlu and aktif_sebepler else ""
                    etiket = f"{id_metni}{sinif_adi} {durum_etiket}{sebep_ek} {skor:.2f}"

                    cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
                    cv2.putText(
                        kare,
                        etiket,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        renk,
                        2,
                    )

                    yeni_kusur_kanidi = (
                        aktif_kusurlu
                        and nesne_id is not None
                        and nesne_id not in id_kanit_kaydedildi
                    )
                    periyodik_kayit = (not aktif_kusurlu) and ((simdi - son_kayit_zamani) >= kayit_araligi_sn)

                    if yeni_kusur_kanidi or periyodik_kayit:
                        kayit_sayaci += 1
                        zaman_damgasi = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        onek = "kusur" if aktif_kusurlu else "tespit"
                        dosya_adi = f"{onek}_{kayit_sayaci:04d}_{sinif_adi}.jpg"
                        gorsel_tam_yol = cikti_klasoru / dosya_adi
                        cv2.imwrite(str(gorsel_tam_yol), kare)
                        yazici.writerow(
                            [
                                zaman_damgasi,
                                kare_sayaci,
                                nesne_id if nesne_id is not None else "-",
                                sinif_adi,
                                durum_etiket,
                                " | ".join(aktif_sebepler) if aktif_sebepler else "-",
                                f"{skor:.2f}",
                                str(gorsel_tam_yol),
                            ]
                        )
                        f.flush()
                        if yeni_kusur_kanidi and nesne_id is not None:
                            id_kanit_kaydedildi.add(nesne_id)
                        if periyodik_kayit:
                            son_kayit_zamani = simdi

            kusur_orani_yuzde = (net_kusurlu / net_gecen_toplam * 100.0) if net_gecen_toplam > 0 else 0.0
            bilgi_metni = (
                f"Net Gecen: {net_gecen_toplam} | Saglam: {net_saglam} | "
                f"Kusurlu: {net_kusurlu} (%{kusur_orani_yuzde:.1f}) | FPS: {fps:.1f}"
            )
            cv2.rectangle(kare, (8, 8), (min(kare.shape[1] - 8, 760), 40), (25, 25, 25), -1)
            cv2.putText(
                kare,
                bilgi_metni,
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            cv2.imshow("Kusur Tespit Sistemi - Hat Sayim ve Hasar Analizi", kare)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Kullanici tarafindan cikis yapildi.")
                break

    cap.release()
    cv2.destroyAllWindows()

    kusur_orani_yuzde = (net_kusurlu / net_gecen_toplam * 100.0) if net_gecen_toplam > 0 else 0.0

    satirlar = [
        "=== KUSUR TESPIT VE NET URUN SAYIM RAPORU ===",
        f"Tarih/Saat          : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Video Kaynagi       : {yol}",
        f"Guven Esigi         : {guven_esigi:.2f}",
        f"Islenen Kare        : {kare_sayaci}",
        f"Net Gecen Urun      : {net_gecen_toplam} adet",
        f"Saglam Urun         : {net_saglam} adet",
        f"Kusurlu Urun        : {net_kusurlu} adet",
        f"Kusur (Fire) Orani  : %{kusur_orani_yuzde:.1f}",
        f"Toplam Kare Tespiti : {toplam_kare_tespiti}",
        f"Kaydedilen Gorsel   : {kayit_sayaci}",
        "--- Sinif Bazli Net Dagilim ---",
    ]

    if sinif_net_sayac:
        for sinif_adi, adet in sorted(sinif_net_sayac.items(), key=lambda x: -x[1]):
            k_adet = sinif_kusurlu_sayac.get(sinif_adi, 0)
            s_adet = adet - k_adet
            kare_adet = sinif_kare_sayac.get(sinif_adi, 0)
            ort_skor = sinif_skor_toplam[sinif_adi] / kare_adet if kare_adet > 0 else 0.0
            satirlar.append(
                f"  * {sinif_adi}: Net {adet} adet (Saglam: {s_adet}, Kusurlu: {k_adet}) "
                f"| {kare_adet} kare tespiti | Ort. Guven: {ort_skor:.2f}"
            )
    else:
        satirlar.append("  * Cizgiyi gecen onayli urun tespit edilmedi.")

    # Yalnizca cizgiyi gecen sayilmis urunlerin kusur sebepleri
    sebep_sayaclari = defaultdict(int)
    for uid in id_sayildi:
        if id_kusurlu.get(uid):
            for sebep in id_kusur_sebep.get(uid, []):
                sebep_ad = sebep.split("(")[0]
                sebep_sayaclari[sebep_ad] += 1

    satirlar.append("--- Tespit Edilen Kusur Turleri ---")
    if sebep_sayaclari:
        for sebep_ad, s_sayi in sorted(sebep_sayaclari.items(), key=lambda x: -x[1]):
            satirlar.append(f"  * {sebep_ad}: {s_sayi} urun")
    else:
        satirlar.append("  * Kusurlu urun kaydi yok.")

    rapor_metni = "\n".join(satirlar)
    print("\n" + rapor_metni + "\n")
    ozet_dosyasi.write_text(rapor_metni + "\n", encoding="utf-8")
    print(f"Rapor dosyasina yazildi -> {ozet_dosyasi}")


if __name__ == "__main__":
    videoyu_isle(
        "data/test2_urun.mp4",
        model_adi="yolo11n.pt",
        guven_esigi=0.45,
        kayit_araligi_sn=1.0,
        min_kare_onay=3,
        cizgi_orani=0.50,
    )