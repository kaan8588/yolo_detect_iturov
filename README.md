# NVIDIA Jetson Orin Nano - YOLO TensorRT Canlı Vana Tespit ve Konumlandırma Kılavuzu

Bu kılavuz, yerel bilgisayarda veya bulutta eğitilmiş olan özel YOLOv8/v11 vana tespit modelinin (`best.pt`), NVIDIA Jetson Orin Nano (JetPack 6.x) üzerinde en yüksek performansla (TensorRT FP16) nasıl derleneceğini, çevre kurulumunun nasıl yapılacağını ve gerçek zamanlı video akışında nasıl koşturulacağını adım adım açıklamaktadır.

## Donanım ve Yazılım Gereksinimleri

* **Donanım:** NVIDIA Jetson Orin Nano (8GB / 4GB)
* **İşletim Sistemi:** Ubuntu 22.04 LTS tabanlı JetPack 6.1 veya JetPack 6.2
* **Derleme API:** NVIDIA CUDA 12.x ve TensorRT 10.x

## Adım 1: Çevre Kurulumu (Environment Setup)

Jetson Orin Nano, ARM64 mimarisine sahip olduğundan, standart `pip install` komutları GPU (CUDA) desteği olmayan CPU tabanlı PyTorch sürümlerini yükler. Bu durum GPU'nun pasif kalmasına neden olur. CUDA hızlandırmasını aktif edebilmek için JetPack 6.1 ile tam uyumlu resmi tekerlekleri (wheels) kurmamız gerekir.

Jetson terminalini açın ve sırasıyla aşağıdaki komutları çalıştırın:

### 1.1. Eski / Uyumsuz Sürümleri Kaldırın

```bash
pip uninstall torch torchvision
```

### 1.2. CUDA Uyumlu PyTorch ve Torchvision Kurulumu

JetPack 6.1 için derlenmiş resmi paketleri yükleyin:

```bash
# PyTorch v2.10.0 (JetPack 6.1 ARM64 uyumlu)
pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.10.0-cp310-cp310-linux_aarch64.whl

# Torchvision v0.25.0 (JetPack 6.1 ARM64 uyumlu)
pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.25.0-cp310-cp310-linux_aarch64.whl
```

### 1.3. Eksik Bağımlılıkların Giderilmesi (cuSPARSELt)

PyTorch'un CUDA bağımlılık hataları vermesini engellemek için `libcusparselt` kütüphanesini sisteme ekleyin:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install libcusparselt0 libcusparselt-dev
```

### 1.4. Ultralytics ve İhracat Araçlarının Kurulumu

```bash
pip install "ultralytics[export]"
```

### 1.5. Kurulumun Doğrulanması

Kurulumun GPU'nuzu başarıyla görüp görmediğini test etmek için terminalde şu komutu çalıştırın:

```bash
python3 -c "import torch; print('CUDA Aktif mi?:', torch.cuda.is_available())"
```

Ekranda `CUDA Aktif mi?: True` çıktısını görmelisiniz.

## Adım 2: Modelin ONNX Formatına Aktarılması

Eğitilen `best.pt` ağırlık dosyasını Jetson'a kopyalayın. Jetson üzerinde en yüksek kararlılık ve en düşük bellek kullanımı için model girdi boyutunu sabit (sabit 640x640) olarak kilitleyerek ONNX formatına ihraç edeceğiz.

Aşağıdaki Python kodunu Jetson üzerinde çalıştırarak `best.onnx` dosyasını üretin:

```python
from ultralytics import YOLO

# Eğitilen PyTorch modelini yükle
model = YOLO("best.pt")

# ONNX formatına ihraç et
# static=True (dynamic=False) ve simplify=True, TensorRT'nin motor optimizasyonunu en üst seviyeye çıkarır.
model.export(format="onnx", imgsz=640, dynamic=False, simplify=True, opset=18)
```

`simplify=True` parametresi model grafik yapısındaki gereksiz matematiksel düğümleri sadeleştirir, `opset=18` ise güncel TensorRT motoruyla tam uyumluluk sağlar.

## Adım 3: Jetson Güç Modunun Maksimuma Alınması

Derleme (Compilation) işlemi GPU ve CPU'yu yoğun bir yük altına sokar. İşlemin yarıda kalmaması veya yavaşlamaması için kartın tüm çekirdeklerini en yüksek frekansa sabitlemeliyiz.

Terminalden şu komutları uygulayın:

```bash
# Jetson Orin Nano'yu maksimum güç moduna (15W / Mode 2) alın
sudo nvpmodel -m 2

# CPU/GPU saat hızlarını maksimuma kilitleyin ve fanı %100 çalıştırın
sudo jetson_clocks
```

## Adım 4: TensorRT Motorunun (.engine) Derlenmesi

ONNX modelimizi NVIDIA'nın resmi derleme aracı `trtexec` ile optimize edilmiş bir TensorRT motoruna dönüştüreceğiz. Sualtı görevlerinde hız ve doğruluğu en iyi dengeleyen hassasiyet modu FP16'dır.

Terminalde şu derleme komutunu çalıştırın:

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=best.onnx \
  --saveEngine=best_fp16.engine \
  --fp16
```

(Bu derleme işlemi Jetson'un donanımına göre birkaç dakika sürebilir).

### Performans Analizi

Derleme bittiğinde terminal ekranında yazan `Mean Latency` değerini kontrol edin. Orin Nano üzerinde YOLOv8n veya YOLO11n modellerinin saf çıkarım gecikmesi ($L$) yaklaşık $4.91\text{ ms}$ seviyelerindedir.

Saniyedeki kare hızı ($FPS$) matematiksel olarak şu formülle hesaplanır:

$$FPS\approx\frac{1000}{L}$$

$$4.91\text{ ms}\text{ gecikme ile} \implies FPS\approx\frac{1000}{4.91}\approx203\text{ FPS}$$

Bu değer, ROV otonom yaklaşma sisteminde sıfır gecikmeli bir kontrol döngüsü kurulabileceğinin kanıtıdır.

## Adım 5: Canlı Çıkarım (Live Inference)

Derlediğiniz `best_fp16.engine` dosyasını kullanarak kameradan gelen canlı görüntüde vana tespiti yapmak için aşağıdaki Python scriptini kullanabilirsiniz.

Eğer ROV üzerinde standart bir GStreamer H.264 kamera akışı varsa `cv2.VideoCapture` parametresini ilgili GStreamer pipeline yapısı ile değiştirebilirsiniz.

```python
import cv2
from ultralytics import YOLO

# 1. Derlenen TensorRT motorunu yükle (Oldukça hızlı yüklenir)
model = YOLO("best_fp16.engine")

# 2. Kamerayı başlat (0: USB portundaki ilk kamera)
cap = cv2.VideoCapture(0)

print("Canlı vana tespiti başlatıldı. Çıkmak için 'q' tuşuna basın.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Kamera akışı okunamadı!")
        break

    # TensorRT motoru üzerinde anlık çıkarım yap
    # conf=0.5: %50 güven skorunun üzerindeki tespitleri yakala
    results = model(frame, conf=0.5, verbose=False)

    # Çıkarım sonuçlarını kare üzerine çizdir
    annotated_frame = results.plot()

    # Sonucu ekranda göster
    cv2.imshow("Jetson Orin Nano - Vana Tespiti (TensorRT FP16)", annotated_frame)
    
    # Çıkış kontrolü
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## Test Sonuçları

Eğitilen modelin validasyon seti üzerindeki performans metrikleri:

| Metrik | Değer |
|--------|-------|
| **Precision** | 0.98 |
| **Recall** | 0.999 |
| **mAP50** | 0.995 |
| **mAP50-95** | 0.95 |
| **Inference Süresi** | ~16 ms/frame |

Aşağıda test setinden seçilen örnek tespit sonuçları yer almaktadır. Tüm görsellerde vana bounding box'ları ve güven skorları model tarafından otomatik olarak çizilmiştir.

### Gerçek Koşullar (Real Conditions)

![Real Conditions 1](test_results/real_conditions_1.jpg)

![Real Conditions 2](test_results/real_conditions_2.jpg)

### Sualtı Frame Tespitleri

![Frame Test 1](test_results/frame_test_1.jpg)

![Frame Test 2](test_results/frame_test_2.jpg)

### Farklı Açı ve Düşük Kontrast

![Side Test](test_results/side_test_1.jpg)

![Low Contrast Test](test_results/low_contrast_test.jpg)

## Sorun Giderme (Troubleshooting)

**"npvmodel veya jetson_clocks command not found" Hatası:**
Bu araçlar sadece yerel Jetson Linux üzerinde çalışır. Komutların başına `sudo` eklediğinizden emin olun veya doğrudan `/usr/sbin/nvpmodel` şeklinde tam adresi çağırın.

**Kameradan Alınan FPS Çok Düşük:**
`cv2.imshow` fonksiyonu GUI üzerinde çizim yaparken gecikme yaratabilir. Gerçek otonom görevlerde `cv2.imshow` satırını yorum satırına alarak ekran kartının sadece sevk algoritmasını beslemesini sağlayın.

**Hassasiyet Kaybı / Yanlış Tespitler:**
INT8 kuantizasyonu Orin üzerinde daha yüksek FPS verse de vana gibi küçük/keskin nesnelerde güven skorlarını düşürür. Bu sebeple projede kararlılık için FP16 motoru derlenmiştir.
