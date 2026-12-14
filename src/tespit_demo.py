import csv
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import cv2
from ultralytics import YOLO


def videoyu_isle(
    video_yolu: str,
    model_adi: str = "yolo11n.pt",
    guven_esigi: float = 0.50,
    kayit_araligi_sn: float = 1.5,
) -> None:
    yol = Path(video_yolu)
    if not yol.exists():
        print(f"Hata: Video dosyasi bulunamadi -> {yol.resolve()}")
        return

    cikti_klasoru = Path("defects")
    cikti_klasoru.mkdir(parents=True, exist_ok=True)
    log_dosyasi = cikti_klasoru / "tespit_log.csv"
    ozet_dosyasi = cikti_klasoru / "rapor_ozeti.txt"

    yeni_dosya = not log_dosyasi.exists()
    with log_dosyasi.open("a", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)
        if yeni_dosya:
            yazici.writerow(["zaman", "kare", "nesne_id", "sinif", "skor", "gorsel_yolu"])

    print(f"Model yukleniyor: {model_adi}")
    model = YOLO(model_adi)

    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        print("Hata: Video akisi acilamadi.")
        return

    onceki_zaman = time.time()
    son_kayit_zamani = 0.0
    kare_sayaci = 0
    kayit_sayaci = 0
    toplam_kare_tespiti = 0

    sinif_benzersiz_idler = defaultdict(set)
    sinif_kare_sayaclari = defaultdict(int)
    sinif_skor_toplamlari = defaultdict(float)

    print("YOLO takip ve urun sayimi aktif. Cikmak icin pencere acikken 'q' tusuna bas.")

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

            sonuclar = model.track(kare, persist=True, conf=guven_esigi, verbose=False)
            anlik_tespit = 0

            for sonuc in sonuclar:
                if sonuc.boxes is None:
                    continue

                idler = (
                    sonuc.boxes.id.int().tolist()
                    if sonuc.boxes.id is not None
                    else [None] * len(sonuc.boxes)
                )

                for kutu, nesne_id in zip(sonuc.boxes, idler):
                    anlik_tespit += 1
                    toplam_kare_tespiti += 1

                    x1, y1, x2, y2 = map(int, kutu.xyxy[0].tolist())
                    skor = float(kutu.conf[0])
                    sinif_id = int(kutu.cls[0])
                    sinif_adi = model.names.get(sinif_id, str(sinif_id))

                    sinif_kare_sayaclari[sinif_adi] += 1
                    sinif_skor_toplamlari[sinif_adi] += skor
                    if nesne_id is not None:
                        sinif_benzersiz_idler[sinif_adi].add(nesne_id)

                    cv2.rectangle(kare, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    id_metni = f"#{nesne_id} " if nesne_id is not None else ""
                    etiket = f"{sinif_adi} {id_metni}{skor:.2f}"
                    cv2.putText(
                        kare,
                        etiket,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

                    if (simdi - son_kayit_zamani) >= kayit_araligi_sn:
                        kayit_sayaci += 1
                        zaman_damgasi = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        dosya_adi = f"tespit_{kayit_sayaci:04d}_{sinif_adi}.jpg"
                        gorsel_tam_yol = cikti_klasoru / dosya_adi
                        cv2.imwrite(str(gorsel_tam_yol), kare)
                        yazici.writerow(
                            [
                                zaman_damgasi,
                                kare_sayaci,
                                nesne_id if nesne_id is not None else "-",
                                sinif_adi,
                                f"{skor:.2f}",
                                str(gorsel_tam_yol),
                            ]
                        )
                        f.flush()
                        son_kayit_zamani = simdi

            toplam_benzersiz_urun = sum(len(idler) for idler in sinif_benzersiz_idler.values())
            bilgi_metni = (
                f"Kare: {kare_sayaci} | Urun(ID): {toplam_benzersiz_urun} | "
                f"Anlik: {anlik_tespit} | FPS: {fps:.1f} | Cikis: q"
            )
            cv2.putText(
                kare,
                bilgi_metni,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            cv2.imshow("Kusur Tespit - Urun Sayim Demo", kare)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Kullanici tarafindan cikis yapildi.")
                break

    cap.release()
    cv2.destroyAllWindows()

    tum_siniflar = set(sinif_kare_sayaclari.keys()) | set(sinif_benzersiz_idler.keys())
    toplam_benzersiz_urun = sum(len(sinif_benzersiz_idler[s]) for s in tum_siniflar)

    satirlar = [
        "=== URUN VE TESPIT OZET RAPORU ===",
        f"Tarih/Saat          : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Video Kaynagi       : {yol}",
        f"Guven Esigi         : {guven_esigi:.2f}",
        f"Islenen Kare        : {kare_sayaci}",
        f"Benzersiz Urun (ID) : {toplam_benzersiz_urun}",
        f"Toplam Kare Tespiti : {toplam_kare_tespiti}",
        f"Kaydedilen Gorsel   : {kayit_sayaci}",
        "--- Sinif Bazli Urun Adedi ---",
    ]

    if tum_siniflar:
        sirali = sorted(
            tum_siniflar,
            key=lambda s: (-len(sinif_benzersiz_idler[s]), -sinif_kare_sayaclari[s]),
        )
        for sinif_adi in sirali:
            benzersiz_adet = len(sinif_benzersiz_idler[sinif_adi])
            kare_adet = sinif_kare_sayaclari[sinif_adi]
            ort_skor = sinif_skor_toplamlari[sinif_adi] / kare_adet if kare_adet > 0 else 0.0
            satirlar.append(
                f"  * {sinif_adi}: {benzersiz_adet} adet (ID) | "
                f"{kare_adet} kare tespiti | Ort. Guven: {ort_skor:.2f}"
            )
    else:
        satirlar.append("  * Belirlenen guven esiginde urun/tespit bulunamadi.")

    rapor_metni = "\n".join(satirlar)
    print("\n" + rapor_metni + "\n")
    ozet_dosyasi.write_text(rapor_metni + "\n", encoding="utf-8")
    print(f"Rapor dosyasina yazildi -> {ozet_dosyasi}")


if __name__ == "__main__":
    videoyu_isle(
        "data/test2_urun.mp4",
        model_adi="yolo11n.pt",
        guven_esigi=0.50,
        kayit_araligi_sn=1.5,
    )