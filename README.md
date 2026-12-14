# Gerçek Zamanlı Hata ve Kusur Tespit Sistemi

Yerel video veya kamera akışından geçen nesneleri/parçaları inceleyen, tespitleri işaretleyen ve kusurlu kareleri kayıt altına alan Python tabanlı görüntü işleme projesi.

\# Gerçek Zamanlı Hata ve Kusur Tespit Sistemi



Yerel `.mp4` video veya kamera akışından kareleri okuyup `OpenCV` ve `Ultralytics YOLO` ile analiz eden, tespitleri kutu ve güven skoruyla görselleştiren, hatalı/hedeflenen kareleri `defects/` klasörüne kaydedip `CSV` ve özet metin raporu üreten Python projesi.



\## Klasör Yapısı



\- `src/tespit\_demo.py`: Video okuma, YOLO çıkarımı, görsel/CSV kaydı ve özet rapor üretimi

\- `data/`: Yerel test videoları (`.gitignore` kapsamında sürüm dışı)

\- `defects/`: Kaydedilen kareler, `tespit\_log.csv` ve `rapor\_ozeti.txt` çıktıları (`.gitignore` kapsamında sürüm dışı)



\## Kurulum ve Çalıştırma



```bash

python -m venv venv

source venv/Scripts/activate

pip install -r requirements.txt

python src/tespit\_demo.py

