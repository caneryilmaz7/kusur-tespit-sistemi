import time
from pathlib import Path
import cv2


def videoyu_isle(video_yolu: str) -> None:
    yol = Path(video_yolu)
    if not yol.exists():
        print(f"Hata: Video dosyasi bulunamadi -> {yol.resolve()}")
        return

    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        print("Hata: Video akisi acilamadi.")
        return

    onceki_zaman = time.time()
    kare_sayaci = 0

    print("Video calisiyor. Cikmak icin pencere acikken 'q' tusuna bas.")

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

        yukseklik, genislik, _ = kare.shape
        x1, y1 = int(genislik * 0.2), int(yukseklik * 0.2)
        x2, y2 = int(genislik * 0.8), int(yukseklik * 0.8)
        cv2.rectangle(kare, (x1, y1), (x2, y2), (0, 200, 0), 2)

        bilgi_metni = f"Kare: {kare_sayaci} | FPS: {fps:.1f} | Cikis: q"
        cv2.putText(
            kare,
            bilgi_metni,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Kusur Tespit - Video Testi", kare)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Kullanici tarafindan cikis yapildi.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    videoyu_isle("data/test_video.mp4")
