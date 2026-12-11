# VisionLab

Fotoğraflarda, videolarda ve webcam görüntüsünde nesne tespiti yapan bir Windows masaüstü uygulaması. Arayüz PyQt6 ile, tespit kısmı Ultralytics YOLO ile yazıldı. Her şey bilgisayarın üzerinde çalışıyor; görüntüler hiçbir yere gönderilmiyor.

![Görüntü tespiti](assets/images/screenshots/image_detection.png)

Bu README iki işe yarıyor. Uygulamayı sadece kullanmak istiyorsan ilk iki bölüm yeterli. Geri kalanında projeyi sıfırdan nasıl yaptığımı, hangi sırayla ilerlediğimi, nerede takılıp neyi neden değiştirdiğimi anlattım. Benzer bir şey yapmak isteyen biri için yol haritası olsun istedim.

## İçindekiler

- [Uygulama neler yapıyor](#uygulama-neler-yapıyor)
- [İndir ve kur](#i̇ndir-ve-kur)
- [Kaynak koddan çalıştırma](#kaynak-koddan-çalıştırma)
- [Projeyi nasıl yaptım](#projeyi-nasıl-yaptım)
  - [1. Önce bir betikle denedim](#1-önce-bir-betikle-denedim)
  - [2. Klasör yapısına karar verdim](#2-klasör-yapısına-karar-verdim)
  - [3. Ayarlar, loglar ve hatalar](#3-ayarlar-loglar-ve-hatalar)
  - [4. Dedektör sınıfı](#4-dedektör-sınıfı)
  - [5. Resim yükleme ve kutu çizme](#5-resim-yükleme-ve-kutu-çizme)
  - [6. Video](#6-video)
  - [7. Kamera](#7-kamera)
  - [8. Hepsini bir arada tutan sınıf](#8-hepsini-bir-arada-tutan-sınıf)
  - [9. Arayüz ve donma sorunu](#9-arayüz-ve-donma-sorunu)
  - [10. Sayfalar](#10-sayfalar)
  - [11. Tasarım](#11-tasarım)
  - [12. Testler](#12-testler)
  - [13. Güvenlik kontrolü](#13-güvenlik-kontrolü)
  - [14. Paketleme](#14-paketleme)
- [Takıldığım yerler](#takıldığım-yerler)
- [Klavye kısayolları](#klavye-kısayolları)
- [Eksikler ve sıradaki işler](#eksikler-ve-sıradaki-işler)
- [Lisanslar](#lisanslar)

## Uygulama neler yapıyor

- **Dashboard:** Son çalışmalar, son 14 günde kaç nesne tespit edildiği, en sık görülen sınıflar ve modelin durumu tek ekranda.
- **Image:** Resmi sürükleyip bırakıyorsun ya da seçiyorsun, Detect'e basıyorsun. Orijinal, sonuç ve yan yana görünüm arasında geçiş yapabiliyorsun. Bulunan her nesnenin sınıfı, güven skoru ve kutu boyutu tabloda. Eşik kaydırıcılarını oynatınca tespit kendiliğinden yeniden çalışıyor. İşaretlenmiş resmi JPG, PNG, WebP ya da BMP olarak kaydedebiliyorsun.
- **Video:** Videoyu önce izleyebiliyor, sonra kare kare işleyebiliyorsun. İlerleme, kalan süre, FPS ve sınıf sayıları canlı görünüyor. İşlem ortasında duraklatıp devam edebilir ya da durdurabilirsin; o ana kadarki sonuç kaybolmuyor. Sonucu MP4 olarak dışa aktarabiliyorsun.
- **Live:** Webcam'i seçip başlatıyorsun; kutular, FPS, çıkarım süresi ve sınıf sayıları canlı akıyor. İstediğin an anlık görüntü alabiliyorsun.
- **History:** Her resim, video ve kamera oturumu kaydediliyor. Türe göre süzebilir, dışa aktarılan dosyayı açabilirsin.
- **Settings:** Model seçimi (YOLO11 n/s/m, YOLO26 n/s, YOLOv8n ya da kendi `.pt` dosyan), varsayılan eşikler, kutu kalınlığı, etiketler, CPU/GPU seçimi, üç tema ve dışa aktarma klasörü.

| Dashboard | Video |
|---|---|
| ![Dashboard](assets/images/screenshots/dashboard.png) | ![Video](assets/images/screenshots/video_detection.png) |

| Live | History |
|---|---|
| ![Live](assets/images/screenshots/live_detection.png) | ![History](assets/images/screenshots/history.png) |

| Settings | About |
|---|---|
| ![Settings](assets/images/screenshots/settings.png) | ![About](assets/images/screenshots/about.png) |

## İndir ve kur

Python kurmana gerek yok.

1. Bu deponun **Releases** sayfasından son `VisionLab-Setup-<sürüm>.exe` dosyasını indir.
2. Çalıştır. Kurulum yönetici izni istemiyor, programı sadece senin kullanıcı hesabına kuruyor.
3. Başlat menüsünden ya da masaüstündeki kısayoldan aç.

Birkaç not:

- Kurulum dosyası imzalı değil, çünkü kod imzalama sertifikası ücretli. Windows "bilgisayarınızı korudu" uyarısı gösterebilir. **Ek bilgi → Yine de çalıştır** diyerek devam edebilirsin. Dosyayı sadece bu deponun Releases sayfasından indir.
- Windows 11'de **Akıllı Uygulama Denetimi** açıksa imzasız programlar hiç açılmıyor ve atlama seçeneği de yok. Bunun tek gerçek çözümü programı imzalamak; şimdilik yapılmadı.
- Varsayılan model (YOLO11 Nano) kurulumun içinde geliyor, yani ilk açılışta internet gerekmiyor. Başka bir model seçersen o bir kere indiriliyor.
- Ayarlar, geçmiş, loglar, indirilen modeller ve dışa aktarılan dosyalar `%LOCALAPPDATA%\VisionLab` klasöründe duruyor. Programı kaldırınca bu klasör silinmiyor, güncellemede de bir şey kaybolmuyor.
- Kaldırmak için: **Ayarlar → Uygulamalar → Yüklü uygulamalar → VisionLab → Kaldır**.
- Kurulum paketi PyTorch'un CPU sürümüyle geliyor. NVIDIA ekran kartıyla çalıştırmak istiyorsan kaynak koddan çalıştırman gerekiyor (aşağıda).

## Kaynak koddan çalıştırma

Windows 10/11 ve Python 3.11 (64-bit) gerekiyor. 3.11'i seçmemin sebebi PyTorch ve Ultralytics paketlerinin bu sürümde sorunsuz kurulması. Daha yeni sürümlerde bazen hazır paket bulunamıyor.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

`Activate.ps1` çalışmazsa PowerShell betik izinlerini açman gerekiyor:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Sanal ortamı etkinleştirmeden de çalıştırabilirsin:

```powershell
.venv\Scripts\python.exe main.py
```

İlk açılışta `yolo11n.pt` (yaklaşık 5 MB) `models/` klasörüne indiriliyor. İnternet yoksa dosyayı <https://github.com/ultralytics/assets/releases> adresinden indirip `models/` içine elle koyabilirsin.

Kullandığım paketler:

- `PyQt6`: arayüz, arka plan iş parçacıkları ve sinyal/slot sistemi
- `ultralytics`: YOLO modelleri (PyTorch'u da beraberinde kuruyor)
- `opencv-python`: video okuma/yazma, webcam, kutu çizme
- `numpy`: görüntüler zaten sayı dizisi, bütün piksel işleri bununla
- `matplotlib`: sınıf başına sayı grafikleri
- `Pillow`: resim yükleme ve telefon fotoğraflarının döndürme bilgisini (EXIF) okuma
- `pytest`, `pytest-qt`: testler

### GPU ile çalıştırmak

Windows'ta `pip install -r requirements.txt` PyTorch'un CPU sürümünü kuruyor. NVIDIA kartın varsa CUDA'lı sürümü kurman gerekiyor. Doğru komutu <https://pytorch.org/get-started/locally/> adresinden seç, şuna benzer bir şey olacak:

```powershell
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Sonra **Settings → Hardware** kısmından Auto ya da GPU'yu seç. GPU bir sebepten çalışmazsa uygulama CPU'ya geçiyor ve nedenini söylüyor.

### Testler

```powershell
python -m pytest
```

Model indirmeyen ve webcam istemeyen hızlı testler için:

```powershell
python -m pytest -m "not model and not hardware"
```

## Projeyi nasıl yaptım

### 1. Önce bir betikle denedim

Arayüze hiç dokunmadan önce YOLO'nun nasıl çalıştığını görmek istedim. Tek bir dosyada şunu yazdım:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model("bus.jpg", conf=0.25)
for box in results[0].boxes:
    print(box.cls, box.conf, box.xyxy)
```

Bu birkaç satır bana projenin geri kalanında işime yarayacak üç şeyi öğretti:

1. Her tespit üç bilgiden oluşuyor: sınıf (`person`, `bus`...), kutunun köşe koordinatları ve modelin ne kadar emin olduğu (0 ile 1 arası güven skoru).
2. `ultralytics` paketini import etmek birkaç saniye sürüyor, çünkü arkasında PyTorch var. Bunu arayüzün açılışında yaparsam pencere donacak.
3. İki ayar sonucu ciddi değiştiriyor. **Confidence** eşiğinin altındaki kutular atılıyor; düşürünce daha çok nesne ama daha çok hata geliyor. **IoU** eşiği aynı nesneye düşen üst üste binmiş kutulardan hangilerinin silineceğini belirliyor (buna NMS deniyor). Varsayılan değerleri 0.25 ve 0.45 bıraktım, denemelerimde en dengeli sonuç bunlardı.

Kullandığım modeller COCO veri setiyle eğitilmiş hazır modeller, yani insan, araba, köpek, bardak, telefon gibi 80 sınıfı tanıyorlar. Kendi modelimi eğitmedim.

Bir de OpenCV'nin renkleri BGR sırasıyla tuttuğunu, Pillow'un ise RGB kullandığını burada fark ettim. İlk denemede insanlar mavimsi görünüyordu. O günden sonra kendime bir kural koydum: **programın içinde her görüntü BGR formatında dolaşır.** Pillow ile açtığım resmi hemen çeviriyorum, ekrana basarken de Qt'ye formatı açıkça söylüyorum.

### 2. Klasör yapısına karar verdim

Betik çalışınca asıl uygulamayı planladım. En önemli kararım tespit kodunu arayüzden tamamen ayırmak oldu:

```
VisionLab/
├── main.py              uygulamayı başlatan dosya
├── core/                tespit motoru (Qt'yi hiç import etmiyor)
│   ├── detector.py          YOLO'yu saran sınıf
│   ├── image_processor.py   resim yükleme ve kutu çizme
│   ├── video_processor.py   video okuma/yazma ve işleme döngüsü
│   ├── camera_manager.py    webcam bulma ve okuma
│   ├── detection_manager.py ayarlar, geçmiş ve ortak dedektör
│   └── errors.py            hata türleri
├── app/                 Qt arayüzü
│   ├── main_window.py
│   ├── app_context.py       motoru Qt sinyallerine bağlayan katman
│   ├── styles.py            temalar ve stil sayfası
│   ├── views/               her sayfa ayrı dosya
│   ├── widgets/             tekrar kullanılan bileşenler
│   └── workers/             arka planda çalışan işler
├── utils/               ayarlar, dosya işlemleri, loglama
├── packaging/           kurulum dosyası üretmek için
├── tests/
└── assets/              ikonlar ve ekran görüntüleri
```

`core/` klasörü Qt'den hiç haberdar değil. Bu sayede motoru pencere açmadan test edebiliyorum, istersem düz bir Python betiğinden de kullanabiliyorum. Sonradan arayüzü baştan tasarladığımda bu karar çok işime yaradı; motora neredeyse hiç dokunmadım.

### 3. Ayarlar, loglar ve hatalar

Kod yazmaya en sıkıcı ama en temel kısımdan başladım.

**Ayarlar** (`utils/config.py`): Bütün ayarları tek bir dataclass'ta topladım ve JSON dosyasına kaydettim:

```python
@dataclass
class AppSettings:
    model_name: str = DEFAULT_MODEL      # "yolo11n.pt"
    confidence: float = 0.25
    iou: float = 0.45
    device: str = "auto"
    theme: str = DEFAULT_THEME
    ...
```

Ayar dosyası elle bozulabilir ya da eski bir sürümden kalmış olabilir. Bu yüzden yüklerken her değeri `validated()` ile geçerli aralığa çekiyorum. Bunun ne kadar gerekli olduğunu temaları yeniden adlandırdığımda gördüm: eski ayar dosyasında artık var olmayan bir tema adı kalmıştı. Bu kontrol sayesinde uygulama hata vermeden varsayılan temaya döndü.

Klasör yollarını da burada tek yerde tuttum. `VISIONLAB_HOME` ortam değişkeniyle veri klasörünü başka yere yönlendirebiliyorum; testler bunu kullanıyor, böylece testler benim gerçek ayarlarımı ve geçmişimi bozmuyor.

**Loglar** (`utils/logger.py`): Belli bir boyuta gelince eskisini arşivleyen bir log dosyası. Kullanıcı bir hata bildirdiğinde bakacağım ilk yer burası.

**Hatalar** (`core/errors.py`): Kullanıcıya `cv2.error: (-215:Assertion failed)` göstermek istemedim. Kendi hata türlerimi yazdım (`ModelLoadError`, `InvalidImageError`, `CameraError`, `ExportError` gibi). Her birinin bir başlığı ve sade bir mesajı var; teknik ayrıntı sadece log dosyasına gidiyor. `to_user_error()` fonksiyonu benim tanımlamadığım hataları da (bellek yetmedi, GPU belleği doldu, paket eksik gibi) anlaşılır bir mesaja çeviriyor.

Bunları en başta yazmak iyi oldu. Hata yönetimini sona bırakınca her yere sonradan `try/except` serpiştirmek zorunda kalıyorsun.

### 4. Dedektör sınıfı

`core/detector.py` içindeki `ObjectDetector` projenin merkezi. Ultralytics'i doğrudan her yerde kullanmak yerine üzerine ince bir katman yazdım.

Önce sonuçların şeklini belirledim:

```python
@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2
```

`frozen=True` yaptım çünkü aynı sonuç birden fazla iş parçacığında okunuyor; değiştirilemez olması içimi rahatlatıyor.

Modelin ham çıktısını bu nesnelere çeviren kısmı ayrı bir fonksiyon (`extract_detections`) olarak yazdım. Model gerektirmediği için NumPy dizileriyle saniyenin altında test edebiliyorum. Resmin dışına taşan kutuları kırpıyor, genişliği ya da yüksekliği sıfır olan kutuları atıyor.

Yükleme sırası şöyle:

1. Ağırlık dosyası yoksa indir. İnen dosya 100 KB'tan küçükse indirme bozulmuş say.
2. Modeli yükle. Dosya bozuksa ya da tespit modeli değilse (segmentasyon modeli gibi) anlaşılır bir hata ver.
3. Cihazı seç: CUDA varsa GPU, yoksa CPU.
4. 64×64'lük boş bir resimle bir deneme yap. GPU burada hata verirse CPU'ya geç ve kullanıcıya söyle.

`import ultralytics` satırını dosyanın başına değil, `load()` metodunun içine koydum. Böylece pencere hemen açılıyor, model arkada yükleniyor.

Aynı modeli birden fazla iş kullanabiliyor (kamera açıkken resim tespiti yapmak gibi). İki tahminin aynı anda çalışmaması için `predict` çağrısını bir kilidin içine aldım.

### 5. Resim yükleme ve kutu çizme

`core/image_processor.py`'de ilk sürüm sadece `cv2.imread` kullanıyordu. İki sorunla karşılaştım:

- Telefondan gelen fotoğraflar yan görünüyordu. Telefon resmi yan kaydedip doğru yönü EXIF bilgisine yazıyor. Pillow ile açıp `ImageOps.exif_transpose` uygulayınca düzeldi.
- `cv2.imread`, Windows'ta Türkçe karakter içeren yolları (`Masaüstü/çiçek.jpg`) açamıyor. Pillow başaramazsa dosyayı `np.fromfile` ile bayt olarak okuyup `cv2.imdecode` ile çözüyorum.

Bunun dışında boş, çok küçük ve aşırı büyük resimleri reddediyorum. Aşırı büyük sınırı önemli: küçük bir dosya açılınca gigabaytlarca piksele dönüşebiliyor ve belleği bitirebiliyor.

Kutuları çizerken dikkat ettiğim şeyler:

- Her sınıfın sabit bir rengi var. İnsan, araba, otobüs gibi sık görülenlere birbirinden çok farklı renkler verdim. Grafiklerdeki çubuklar da aynı renkleri kullanıyor.
- Çizgi kalınlığı ve yazı boyutu resmin boyutuna göre değişiyor. Yoksa 4K fotoğrafta etiketler okunmuyordu.
- Büyük kutuları önce çiziyorum ki küçük nesnelerin etiketleri altta kalmasın.
- Etiket kutunun üstüne sığmazsa içine giriyor, resmin kenarından taşmıyor.
- Etiket yazısının rengi arka planın açıklığına göre siyah ya da beyaz seçiliyor.

### 6. Video

`core/video_processor.py`'de `VideoReader` ve `VideoWriter` diye iki sınıf var. İkisini de `with` ile kullanılacak şekilde yazdım ki hata olsa bile dosya kapansın.

Burada da Türkçe karakter sorunu çıktı: OpenCV'nin video tarafı bazı Türkçe yolları açamıyor. Açamadığında videoyu geçici bir klasöre düz bir adla kopyalayıp oradan açıyorum. Bazı videolar FPS değerini 0 ya da 1000 gibi saçma bildiriyor; o durumda 30 kabul ediyorum. Yazarken önce MP4 deniyorum, olmazsa AVI'ye düşüyorum.

İşleme döngüsü `process_video()` Qt'den habersiz. Arayüzle üç fonksiyon üzerinden konuşuyor: her kare bittiğinde ilerleme bildiren, her kareden önce "durayım mı" diye soran ve güncel eşikleri okuyan. Son fonksiyon sayesinde video işlenirken kaydırıcıyı oynatınca sonraki kareler yeni eşikle işleniyor.

Burada bir sayma sorunu düşünmem gerekti. Bir kişi videoda 300 karede görünüyorsa "300 kişi" demek yanlış. Bu yüzden her sınıf için **aynı karede görülen en yüksek sayıyı** tutuyorum. Kesin değil (gerçek sayım için nesne takibi gerekir), ama toplam tespit sayısından çok daha anlamlı. İkisini de ayrı ayrı gösteriyorum.

### 7. Kamera

`core/camera_manager.py`'de kameraları bulmak için 0'dan 4'e kadar indeksleri deniyorum. Boş indeksleri denerken OpenCV terminale kırmızı uyarılar basıyordu, tarama sırasında onları susturdum.

Kamerayı açarken önce Windows'un DirectShow arka ucunu deniyorum, çözünürlüğü 1280×720 yapıyorum ve tamponu 1 kareye indiriyorum. Tampon büyük olunca eski kareler birikiyor ve görüntü saniyelerce geriden geliyordu. Bazı kameralar açılışta birkaç boş kare yolluyor, onları bekliyorum. Üst üste 30 boş kare gelirse bağlantının koptuğunu varsayıyorum.

Kamera açılmazsa en sık sebep Windows'un kamera gizlilik ayarı oluyor, hata mesajında bunu da hatırlatıyorum.

OpenCV kameraların adını veremiyor, sadece numara veriyor. Adları Qt Multimedia'dan alıp sayılar tutuyorsa numaralarla eşleştiriyorum. Tutmuyorsa "Camera 0" gibi genel adlar görünüyor.

### 8. Hepsini bir arada tutan sınıf

Sayfalar çoğalınca her sayfanın kendi modelini yüklemesi saçma oldu: bellek katlanıyor, her sayfa geçişinde bekliyorsun. `core/detection_manager.py`'deki `DetectionManager` tek bir dedektörü paylaştırıyor. Ayarlarda model değişince eski dedektörü bırakıyor, bir sonraki istekte yenisini yüklüyor.

Modelin durumunu (`idle`, `loading`, `ready`, `error`) dinleyenlere haber veriyor. Üst bardaki yeşil nokta ve `yolo11 nano · cpu` yazısı buradan besleniyor.

Geçmiş de burada: her çalışma `data/history.json` dosyasına bir kayıt olarak yazılıyor (tür, dosya adı, kaç nesne, sınıf dağılımı, süre, model). Dashboard'daki bütün sayılar bu kayıtlardan hesaplanıyor.

### 9. Arayüz ve donma sorunu

Arayüzün ilk hâlinde Detect butonuna basınca tespiti doğrudan butonun fonksiyonunda çağırıyordum. Pencere birkaç saniye donuyor, Windows "Yanıt vermiyor" diyordu. Qt'de bütün arayüz tek bir iş parçacığında çiziliyor; o iş parçacığını meşgul edersen her şey duruyor.

Çözüm, yavaş her işi (model yükleme, tespit, video, kamera) `QThread` ile arka plana almak oldu. Arka plandaki iş bitince sonucu bir sinyalle gönderiyor, Qt de bunu güvenli şekilde arayüze taşıyor. Bundan sonra kendime şu kuralı koydum: **arayüz iş parçacığında asla tespit yapılmaz.**

Bütün arka plan işleri `app/workers/base.py`'deki `BaseWorker`'dan türüyor. Ortak üç özelliği var:

- **Durdurma:** İş parçacığını zorla öldürmek kamerayı ya da dosyayı açık bırakabiliyor. Onun yerine bir bayrak kaldırıyorum, iş her karede bayrağa bakıp temiz şekilde çıkıyor.
- **Duraklatma:** Duraklatılınca bekliyor, durdurulursa uyanıp çıkıyor.
- **Hata bildirme:** Her hatayı logluyor ve arayüze gönderiyor. Hiçbir hata sessizce kaybolmuyor.

Video ve kamerada bir sorun daha çıktı. İşleyici saniyede 30 kare üretip ekran 20'sini çizebiliyorsa, her kareyi sinyalle göndermek bir kuyruk oluşturuyor; bellek büyüyor ve görüntü giderek geride kalıyordu. Bunun için `FrameBuffer` diye küçük bir sınıf yazdım. En fazla bir bekleyen kare tutuyor; yeni kare gelince eskisinin üzerine yazıyor:

```python
class FrameBuffer:
    def put(self, frame) -> bool:
        with self._lock:
            was_empty = self._frame is None
            self._frame = frame
            return was_empty      # arayüze haber vermek gerekiyor mu

    def take(self):
        with self._lock:
            frame, self._frame = self._frame, None
            return frame
```

Arayüz hazır olunca en yeni kareyi alıyor, aradakiler atlanıyor. Bellek sabit, görüntü hep güncel.

Motorla arayüz arasındaki köprü `app/app_context.py`'deki `AppContext`. Ayarlar, geçmiş, tema ve model durumu değişince sinyal yayıyor (`settingsChanged`, `historyChanged`, `themeChanged`, `modelStatusChanged`...). Sayfalar birbirini tanımıyor; Image sayfası yeni bir kayıt eklediğinde Dashboard'u çağırmıyor, sadece `historyChanged` yayılıyor ve ilgilenen sayfa kendini güncelliyor.

Model durumu bazen arka plan iş parçacığından geliyor. Arayüze o iş parçacığından dokunmak çökmeye yol açtığı için durumu önce bir sinyalle ana iş parçacığına taşıyorum.

### 10. Sayfalar

Her sayfa `app/views/` altında ayrı bir dosya. Ortak bileşenleri (buton, kart, başlık, etiketli kaydırıcı, segmentli seçici) `app/widgets/controls.py`'de topladım ki her sayfada yeniden yazmayayım.

Image sayfasında küçük ama önemli iki detay var:

- Kaydırıcıyı her kıpırdatışta tespit çalıştırmıyorum. Kaydırıcı durduktan 350 ms sonra bir kez çalışıyor. Yoksa kaydırırken onlarca gereksiz tespit kuyruğa giriyordu.
- Tespit sürerken kaydırıcıyı değiştirirsen yeni bir iş başlatmıyorum, mevcut iş bitince son değerlerle bir kez daha çalıştırıyorum.

Aynı resmi tekrar tespit etmek geçmişe yeni kayıt eklemiyor, eskisini güncelliyor.

`main.py` açılışta şunları yapıyor: paketler eksik mi diye bakıyor (import etmeden, hızlı olsun diye), klasörleri ve logu hazırlıyor, beklenmeyen bir hata olursa log dosyasının yerini gösteren bir pencere açan genel bir hata yakalayıcı kuruyor, pencereyi açıyor ve modeli **pencere açıldıktan sonra** arkada yüklemeye başlıyor. Kullanıcı ilk resmi seçene kadar model genelde hazır oluyor. Pencere kapanırken de bütün arka plan işlerini durdurup kamerayı bırakıyor.

### 11. Tasarım

İlk çalışan sürümün görüntüsünden memnun değildim. Mor-lacivert renk geçişleri, her yerde aynı yuvarlak kartlar, büyük bir "hoş geldin" afişi... Çalışıyordu ama hazır bir şablon gibi duruyordu, kimliği yoktu.

Birkaç farklı yön denedim: koyu profesyonel bir stüdyo görünümü, sade açık bir görünüm, osiloskop ve terminal havasında bir "laboratuvar cihazı" görünümü ve Windows 11 tarzı. Sonunda bordo-mercan tonlarında bir panel tasarımından ilham alıp laboratuvar cihazı fikriyle birleştirdim. İlk karışım fazla kırmızı oldu; zemini beyaza çektim, bordoyu sadece üst bar gibi çapa görevi gören yerlerde, mercanı da ana butonlar ve önemli sayılar gibi küçük vurgularda bıraktım. En son menüyü soldan üste taşıdım; yatayda yer bol olduğu için ikonların yanına sayfa adlarını da yazabildim.

Kendime koyduğum kurallar:

- Bordo yapı için, mercan ana eylem için, yeşil "hazır / tamam" için. Başka renk yok.
- Sayılar, durumlar ve alttaki komut satırı monospace yazıyla (Consolas), bir ölçüm cihazı gibi okunsun.
- Görüntü alanları her zaman koyu, çünkü renkli kutular koyu zeminde daha iyi seçiliyor. Üzerine ince bir ızgara ve vizör köşeleri ekledim.
- Renk geçişi (gradient) yok.

Teknik tarafı:

- Bütün renkler `app/styles.py`'deki `Theme` sınıfında. Kodun hiçbir yerinde `"#E0584B"` gibi sabit renk yazmıyorum, hep `theme().accent` diyorum. Yeni tema eklemek bir sözlüğe bir kayıt eklemekten ibaret. Şu an üç tema var: Studio Light, Studio Maroon ve Studio Graphite.
- Qt bileşenlerini CSS'e benzeyen QSS ile stillendiriyorum. `build_stylesheet(theme)` temanın renkleriyle bütün stil sayfasını üretiyor.
- Halka grafik, ızgaralı görüntü alanı, 14 günlük aktivite grafiği gibi şeyleri QSS ile yapmak mümkün değildi, `QPainter` ile kendim çizdim (`app/widgets/studio.py`). Renkleri çizim anında okudukları için tema değişince sadece yeniden çizdirmek yetiyor.
- İkonlar `stroke="currentColor"` kullanan SVG dosyaları. Yüklerken `currentColor` yerine temanın rengini yazıyorum, tema değişince ikonlar da kendiliğinden yenileniyor.

Tasarımı baştan değiştirmek, motoru en başta arayüzden ayırdığım için sandığımdan çok daha kolay oldu.

### 12. Testler

Testleri her parçayı bitirdikçe yazdım, sona bırakmadım. Toplam 93 test var.

| Dosya | Ne kontrol ediliyor |
|---|---|
| `test_detector.py` | Kutu çıkarma, kırpma, güven filtresi, cihaz seçimi; gerçek modelle `bus.jpg` üzerinde otobüs ve insanlar bulunuyor mu |
| `test_image_processing.py` | Resim yükleme, EXIF, bozuk/boş/küçük dosyalar, Türkçe karakterli yollar, çizim |
| `test_video_processing.py` | Video okuma/yazma, FPS hesabı, durdurma, sınıf sayma |
| `test_file_handler.py` | Dosya adları, aynı ada sahip dosyanın üzerine yazmama, dışa aktarma |
| `test_config_history.py` | Ayarların doğrulanması, eski tema adları, geçmiş istatistikleri |
| `test_camera.py` | Kamera adı eşleştirme; webcam varsa gerçekten açma ve okuma |
| `test_gui.py` | Pencere, sayfa geçişleri, butonlar, hata mesajları, uçtan uca resim ve video tespiti, tema |
| `test_main.py` | Eksik paket kontrolü |
| `test_security.py` | Analitik ve otomatik paket kurulumunun kapalı olması, geçmişten sadece medya dosyalarının açılması, paketlenmiş uygulamanın veri klasörü |

Arayüz testleri pencereyi ekran olmadan açıyor (`QT_QPA_PLATFORM=offscreen`). Örneğin uçtan uca testte `bus.jpg` yükleniyor, Detect'e basılıyor, arayüzün donmadığı (buton kilitli, iş arkada çalışıyor) kontrol ediliyor, sonuç bekleniyor ve geçmişe tek kayıt düştüğüne bakılıyor.

`pytest.ini` içinde üç işaret var: `model` (model ağırlığı lazım, indirilemezse atlanıyor), `gui` (Qt penceresi açıyor) ve `hardware` (webcam lazım, yoksa atlanıyor).

README'deki ekran görüntülerini de elle almadım. `scripts/capture_screenshots.py` uygulamayı açıp örnek resimlerde gerçekten tespit yapıyor ve görüntüleri kaydediyor:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"; $env:QT_QPA_FONTDIR = "C:\Windows\Fonts"; python scripts\capture_screenshots.py
```

### 13. Güvenlik kontrolü

Uygulama bitince bir de güvenlik gözüyle baştan sona baktım. Bulduklarım:

- **Ultralytics veri gönderiyordu.** Varsayılan ayarında her tahminde anonim kullanım bilgisi (sürüm, işlemci, model adı; görüntü değil) gönderiyor, güncelleme kontrolü yapıyor. "Her şey yerelde" dediğim bir uygulamada bunu istemedim. `core/detector.py` Ultralytics'i yüklemeden önce `YOLO_OFFLINE=1` ayarlıyor ve analitiği ayrıca kapatıyor. Artık tek ağ erişimi model ağırlıklarının GitHub'dan indirilmesi.
- **Kendiliğinden paket kurma.** Ultralytics eksik gördüğü paketleri kendisi `pip install` edebiliyor. `YOLO_AUTOINSTALL=false` ile kapattım.
- **Özel model dosyaları kod çalıştırabilir.** `.pt` dosyaları Python'un pickle biçiminde; yüklenirken içindeki kod çalışabiliyor. Bunu tamamen engellemenin yolu yok, ama Settings'te özel model eklerken bir uyarı ve onay penceresi çıkıyor. Sadece kendi eğittiğin ya da güvendiğin bir yerden aldığın modelleri kullan.
- **Geçmişten dosya açma.** `history.json` elle düzenlenip içine bir `.exe` yolu yazılırsa "Open exported file" onu çalıştırabilirdi. Artık sadece var olan resim ve video dosyaları açılıyor.
- Hata pencereleri ve bildirimler metni düz metin olarak gösteriyor, HTML olarak yorumlamıyor.

Bunların dışında yerel dosyaları değiştirebilen birine karşı tam koruma hedeflemedim; proje klasörüne yazabilen biri zaten kodu da değiştirebilir. Resim ve video çözen kütüphaneler (OpenCV, Pillow) dışarıdan gelen dosyaları işlediği için paketleri güncel tutmak önemli:

```powershell
pip install -U -r requirements.txt
```

### 14. Paketleme

Son adım, Python bilmeyen birinin de programı kurabilmesiydi. İki araç kullandım:

1. **PyInstaller** (`packaging/visionlab.spec`): Python'u, bütün paketleri, ikonları ve varsayılan modeli `dist\VisionLab\` klasörüne topluyor. İçinde çift tıklanabilir bir `VisionLab.exe` var.
2. **Inno Setup** (`packaging/installer.iss`): Bu klasörü tek bir kurulum dosyasına çeviriyor. Başlat menüsü ve masaüstü kısayolu oluşturuyor, kaldırmayı destekliyor, Türkçe ve İngilizce çalışıyor.

İkisini de çalıştıran bir betik yazdım:

```powershell
.\packaging\build.ps1
```

Inno Setup kurulu değilse betik sadece ilk adımı yapıyor. Kurmak için:

```powershell
winget install JRSoftware.InnoSetup
```

Paketlenmiş uygulama kaynak koddan farklı davranmak zorunda kaldı. Program kurulduğu klasöre yazamayabiliyor ve o klasör her güncellemede silinip yeniden yazılıyor. Bu yüzden `utils/config.py` paketlenmiş hâlde kullanıcı verisini `%LOCALAPPDATA%\VisionLab` altına yazıyor, ikonlar ve gömülü model gibi salt okunur dosyaları ise paketin içinden okuyor. Konsol penceresi olmayan bir programda `sys.stdout` da yok; ekrana yazmaya çalışan kütüphaneler çökmesin diye `main.py` çıktıyı boşa yönlendiriyor.

Kurulum dosyasını elle üretmek yerine GitHub'ın yapmasını istedim. `.github/workflows/release.yml`, depoya `v1.0.0` gibi bir sürüm etiketi gönderildiğinde testleri çalıştırıyor, kurulum dosyasını GitHub'ın Windows sunucusunda sıfırdan üretiyor ve Releases sayfasına ekliyor:

```powershell
git tag v1.0.0
```

```powershell
git push origin v1.0.0
```

Uygulamanın ikonu da (`assets/icons/app.ico`) logodan üretiliyor:

```powershell
python packaging\make_icon.py
```

## Takıldığım yerler

Geliştirme sırasında beni en çok uğraştıran hatalar ve çözümleri:

- **Pencere kapanırken ara sıra çöküyordu.** Sağ üstte çıkan bildirimlerin zamanlayıcısı, pencere kapandıktan sonra tetiklenip silinmiş bir nesneye dokunuyordu. Zamanlayıcıyı bildirimin çocuğu yaptım, artık bildirimle birlikte siliniyor. Qt'de bir nesnenin ne zaman silineceğini ebeveyni belirliyor; bunu bu hatayla öğrendim.
- **Sayfa kapandıktan sonra gelen sinyaller çökme yapıyordu.** Sinyalleri `lambda` ile bağladığımda, sayfa silinse bile bağlantı yaşamaya devam ediyordu. Normal metotlara bağlayınca Qt bağlantıyı kendisi koparıyor.
- **Video önizlemesinde iki oynatıcı aynı anda çalışabiliyordu.** Eski oynatıcı bitmeden yenisi başlıyordu. Yenisini başlatmadan önce eskisini durdurup bitmesini bekliyorum.
- **Açılışta kısa bir donma vardı.** GPU'ları listelemek için PyTorch'u ana iş parçacığında import ediyordum. Bu taramayı da model yükleyen arka plan işine taşıdım.
- **Ayarları kaydedince sayfalardaki eşikler sıfırlanıyordu.** Her ayar değişikliğinde kaydırıcıları varsayılana çekiyordum. Artık sadece kayıtlı varsayılan değerler gerçekten değiştiyse güncelleniyorlar.
- **Ekransız alınan ekran görüntülerinde yazılar yoktu.** Ekransız modda Qt yazı tiplerini bulamıyordu. `QT_QPA_FONTDIR=C:\Windows\Fonts` ayarı çözdü.
- **Bozuk bir resim "eksik paket" hatası veriyordu.** Ultralytics, Pillow'un açamadığı dosyalarda HEIC eklentisini deniyor. Bilgisayarımda Windows'un Akıllı Uygulama Denetimi bu eklentinin DLL dosyasını engelleyince `ImportError` oluşuyordu. Resim yüklerken bu hatayı da "resim okunamadı" olarak ele aldım. Bunu testler yakaladı; elle denesem muhtemelen fark etmezdim.
- **Kendi derlediğim exe'yi kendi bilgisayarımda açamadım.** Yine Akıllı Uygulama Denetimi, imzasız olduğu için engelledi. Paketlenmiş hâle özel kod yollarını bu yüzden testlerle kontrol ediyorum; asıl denemeyi bu özelliğin kapalı olduğu bir bilgisayarda yapmak gerekiyor.

## Klavye kısayolları

| Tuşlar | İşlem |
|---|---|
| `Ctrl+1` … `Ctrl+7` | Sayfalar arasında geçiş (Dashboard, Image, Video, Live, History, Settings, About) |
| `Ctrl+O` | Resim aç |
| `Ctrl+D` | Tespit et |
| `Ctrl+S` | İşaretlenmiş resmi kaydet |

## Eksikler ve sıradaki işler

Bilinen eksikler:

- Kurulum dosyası imzasız. Bunu çözmek için bir kod imzalama sertifikası ya da Microsoft'un Trusted Signing (yeni adıyla Artifact Signing) gibi ücretli bir hizmeti gerekiyor. İmza, `packaging/build.ps1` içinde paketleme bittikten sonra `signtool` ile eklenebilir.
- Kurulum paketi büyük; açılmış hâli yaklaşık 900 MB ve bunun çoğu PyTorch.
- CPU'da YOLO11n ile 1280×720 canlı tespit benim dizüstümde yaklaşık 10 FPS. Büyük modeller daha yavaş.
- Kamera adları sıraya göre eşleştiriliyor; sayılar tutmazsa "Camera 0" gibi genel adlar görünüyor.
- Dışa aktarılan videolarda ses yok, çünkü OpenCV sadece görüntü yazıyor.
- Kare hızı değişken olan videolarda süreler biraz yanlış görünebiliyor.
- Modeller hazır COCO modelleri (80 sınıf); arayüzden model eğitmek yok.

Sırada yapmak istediklerim:

- Nesne takibi (ByteTrack gibi) ile videodaki her nesneyi bir kez saymak
- Sadece seçili sınıfları tespit etme ve belli bir bölgede nesne görülünce uyarı
- Bir klasördeki bütün resimleri toplu işleme, sonuçları CSV/JSON olarak kaydetme
- Segmentasyon ve poz modelleri
- Daha hızlı çıkarım için ONNX ya da OpenVINO
- Türkçe arayüz

## Lisanslar

- Ultralytics kütüphanesi ve YOLO modelleri © Ultralytics, **AGPL-3.0** lisanslı. Bu uygulamayı dağıtırsan bu lisansın koşullarına uyman gerekiyor.
- İkonlar [Feather Icons](https://feathericons.com) tabanlı (MIT).
- Testlerde ve ekran görüntülerinde kullanılan örnek resimler (`bus.jpg`, `zidane.jpg`) Ultralytics paketiyle birlikte geliyor.
