Uydu görüntüleri üzerinde piksel bazlı alan ve nesne ayrımı (görüntü segmentasyonu) yapmak için U-Net mimarisi kurduğum derin öğrenme projesi.

### Neler Öğrendim ve Yaptım?

* Klasik görüntü sınıflandırmadan farklı olarak görüntü segmentasyonunda amacın tüm fotoğrafa tek bir etiket vermek değil, fotoğraftaki her bir pikselin neye ait olduğunu bulmak olduğunu öğrendim.
* Veri setindeki klasörleri gezerek her uydu fotoğrafını ona karşılık gelen maske dosyasıyla eşleştirdim. OpenCV görüntüleri BGR formatında okuduğu için renklerin bozulmaması adına RGB'ye çevirdim ve maskeler sadece siyah-beyaz alan bilgisi taşıdığı için tek kanallı gri tonlamaya dönüştürdüm.
* Eğitimin hızlı ve standart ilerlemesi için tüm görüntüleri ve maskeleri `128x128` boyutuna getirdim, piksel değerlerini 0-1 aralığına ölçekledim ve verinin %80'ini eğitim, %20'sini doğrulama seti olarak ayırdım.
* Görüntüyü küçültüp genel hatları çıkarırken kaybettiğimiz ince sınır detaylarını geri büyütme aşamasında koruyabilmek için, katmanlar arası doğrudan bağlantı kuran U-Net mimarisini Keras katmanlarıyla kodlayıp kendi veri setimle sıfırdan eğittiim.
* Eğitim sürecini daha verimli yönetebilmek için en iyi ağırlıkları otomatik kaydetme, öğrenme tıkandığında öğrenme oranını düşürme ve model ezberlemeye başladığında eğitimi erken durdurma mekanizmalarını kullandım.
* Eğitim sonunda kayıp grafiklerini inceledim; doğrulama verisinden seçtiğim örnekler üzerinde modelin ürettiği ham olasılıkları eşik değeriyle net siyah-beyaz maskelere çevirip orijinal görüntü ve gerçek maskeyle yan yana çizdirerek sonuçları karşılaştırdım.

### Kullanılan Araçlar

Python, TensorFlow / Keras, OpenCV, NumPy, Scikit-Learn, Matplotlib

### Birkaç çıktı
<img width="994" height="473" alt="Ekran görüntüsü 2026-09-09 182642" src="https://github.com/user-attachments/assets/01df4c80-3a85-4f44-9e27-c90a1c56d5ba" />

