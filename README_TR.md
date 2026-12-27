# AZiL Flash AI · Deney dalı

[İngilizce](README.md) · [v0.7 kurulum kılavuzu](README.tr.md) · [Ölçümler](BENCHMARKS.md) · [Deney yöntemi](RESEARCH.md)

## v1.0 adayı

Bu dal v0.7 motoruna isteğe bağlı, aynı bağlam içinde çalışan bir ön ek önbelleği ekler. v0.8 motor yaması ayrı bir deneydir. Çalışan kurulum, model ağırlıkları ve doğal yönlendirme kodu korunur. Aday, bağımsız bir C++ deney uygulamasıdır. Gece Editörü ve llama-cli kendiliğinden bu özelliği kullanmaz.

Ortak talimatın tokenları birebir eşleşiyorsa ilk isteğin durumunu RAM'de tutup ikinci istekte geri yüklüyoruz. Sonraki tokenı tahmin edebilmek için en az bir yeni giriş tokenı bırakıyoruz. Tek kayıt için 256 MiB sınırı var. Anahtar, uzunluk veya durum geçersizse normal hesaplamaya dönülür. Model, bağlam veya adaptör değişiminde kayıt atılmalıdır. Program kapanınca kayıt silinir. Güvenilmeyen bir dosyadan KV verisi yüklenmez.

## Doğrulanan sonuçlar

| İki istek, dört tekrar | v0.7 medyan | Aday medyan | Süre azalması |
|---|---:|---:|---:|
| Yazım görevi, 10 ortak token | 25,66 sn | 20,01 sn | %22,01 |
| Matematik, 6 ortak token | 19,65 sn | 14,27 sn | %27,37 |

Matematikte değiştirilmemiş b13709 medyanı 25,31 sn, aynı 8.064 MiB RAM tavanını kullanan ek kontrol 26,71 sn oldu. Doğal b13709 bu sınırı desteklemiyor ve 12.096 MiB ayırdı. Adayın fiziksel disk okuması v0.7’ye göre %28,86 azaldı. Sayaç aynı fiziksel diskteki diğer işlemleri de içerir.

İki seride örneklenen tüm tokenlar ve ortak ön ek hesaba katıldıktan sonraki uzman sıraları eşleşti. Kazanç ilk girdinin tekrar hesaplanmamasından geldi. Sürekli üretimde 3 token/sn doğrulanmadı. Kısa sentetik testlerden romanın toplam işlem süresi çıkarılamaz.

## Tekrar çalıştırma

1. [Temel kurulum](README.tr.md) ve [derleme adımlarını](RESEARCH.md) izleyin. Kaynaklar b13709, Windows x64, CUDA ve Visual Studio 2022 ortamını hedefler. Modelin iki parçasını yerel tutun.
2. Boş bir özel çalışma klasöründe derleme yapın. Motor DLL dosyalarını ilgili sürüm klasörlerinde bırakın. Python testlerinde -O kullanmayın.
3. Disk numarasını yerel sürücünüzle eşleştirin. Deney JSON dosyaları bu makinedeki PhysicalDrive2 değerini örnek alır. Yanlış seçim başka diskin okumasını gösterir.
4. Seri koşular için RESEARCH.md içindeki komutları kullanın. Sonuçları daha önce kullanılmamış bir klasöre yazın. Ölçüm sırasında ikinci model veya disk testi başlatmayın.

## Deney kararları

- Ön ek tekrar kullanımı, yalnızca eşleşen talimatlar için v1.0 adayıdır.
- Simülasyonda maliyet puanı iki izde de adaptif azaltmanın gerisinde kaldı. Geleceği bilen MIN yalnızca kuramsal sınırdır.
- Mikrobatch ve eş zamanlı iş denemelerinde yönlendirme veya token farkları görüldü. Deneysel gözlemci hiçbir ek okuma yapmadı. Bu yöntemler adayda kapalıdır.
- Kullanılan kaynaklar ve lisanslar [NOTICE.md](NOTICE.md) içinde listelenmiştir. Özel metinler, model, geçici durumlar ve ham izler paylaşılmaz.

### Disk kararı

Salt okunur denemede 2 MiB blok 3.115 MiB/sn ile en yüksek medyanı verdi. Gerçek motorda dilim sayısı aynı kalırken okuma parçası sayısı 11.018’den 22.036’ya yükseldi. Sekiz koşuda 2 MiB ayarı 32,54 sn, 3 MiB ayarı 25,85 sn medyanla tamamlandı. Aktarım tamponu sayıları da farklıydı. Mevcut 8 işçi, 16 istek ve 3 MiB profili korundu.
