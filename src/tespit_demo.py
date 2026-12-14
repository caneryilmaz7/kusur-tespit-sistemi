import time
from pathlib import Path
import cv2
from ultralytics import YOLO


def videoyu_isle(
    video_yolu: str,
    model_adi: str = "yolo11n.pt",
    guven_esigi: float = 0.40,
) -> None:
    yol = Path(video_yolu)
    if not yol.exists():
        print(f"Hata: Video dosyasi bulunamadi -> {yol.resolve()}")
        return

    print(f"Model yukleniyor: {model_adi}")
    model = YOLO(model_adi)

    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        print("Hata: Video akisi acilamadi.")
        return

    onceki_zaman = time.time()
    kare_sayaci = 0

    print("YOLO tespit calisiyor. Cikmak icin pencere acikken 'q' tusuna bas.")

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

        sonuclar = model(kare, conf=guven_esigi, verbose=False)
        tespit_sayisi = 0

        for sonuc in sonuclar:
            for kutu in sonuc.boxes:
                tespit_sayisi += 1
                x1, y1, x2, y2 = map(int, kutu.xyxy[0].tolist())
                skor = float(kutu.conf[0])
                sinif_id = int(kutu.cls[0])
                sinif_adi = model.names.get(sinif_id, str(sinif_id))

                cv2.rectangle(kare, (x1, y1), (x2, y2), (0, 220, 0), 2)
                etiket = f"{sinif_adi} {skor:.2f}"
                cv2.putText(
                    kare,
                    etiket,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        bilgi_metni = (
            f"Kare: {kare_sayaci} | Tespit: {tespit_sayisi} | "
            f"Esik: {guven_esigi:.2f} | FPS: {fps:.1f} | Cikis: q"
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

        cv2.imshow("Kusur Tespit - YOLO Demo", kare)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Kullanici tarafindan cikis yapildi.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    videoyu_isle("data/test_video.mp4", model_adi="yolo11n.pt", guven_esigi=0.40)
