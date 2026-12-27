# AZiL Flash AI

[English](README.md) · [Türkçe](README.tr.md)

AZiL, ağırlıkları RAM ve VRAM kapasitesini aşan bir uzmanlar karışımı modelini tek GPU ile çalıştırırken diskten okunan veriyi azaltmayı araştırır. Yamalar Windows x64 üzerinde **llama.cpp b13709** ve DeepSeek V4 Flash Q2_K_S ağırlık düzeniyle sınandı. Uzman seçimi, kuantizasyon ve model ağırlıkları korunur.

## Araştırma dalı

[v1.0 adayının Türkçe kılavuzu](README_TR.md) ve [ölçüm raporu](BENCHMARKS.md) ayrı dosyalardadır. Aşağıdaki v0.7 kurulum adımları geçerliliğini korur.

## Expert Cache v0.7

[Anonim A/B verisi](benchmarks/v07.json) · [Motor yaması](patches/03-demand-cache.patch) · [Deney aracı](src/benchmark_v07.cpp)

v0.6 ve v0.7 aynı 3 MiB okuma sınırını, 8 işçiyi ve 16 aktarım yuvasını kullanır. v0.7, GPU önbelleğinde bulunmayan uzmanlara ait 2,625 MiB dilimleri RAM’de tutmak için her dilimin geçmiş talep sayısını kullanır. Kalibrasyon profilindeki dilimlere üç puan eklenir. Bellek dolduğunda yalnızca daha yüksek puanlı bir dilim düşük puanlı bir dilimin yerini alır. Eşit puanlı olası kurbanlar arasından en eski erişim seçilir. Bekleyen GPU kopyaları tamamlanmadan yerleri yeniden kullanılmaz.

Tahmin, hangi verinin saklanacağını belirler. İstenmeyen uzmanlar için okuma başlatılmaz. Eski yöntem de talep üzerine okur. Bu nedenle spekülatif okumalarda ek bir azalma iddiası yoktur. İki yöntemin de varsayılan GPU öncelik bonusu sıfırdır. v0.7 deneyseldir ve açıkça etkinleştirilir.

Tek yükleme ve A–B–B–A sırasıyla iki yeni istem üzerinde 384 üretim adımı ölçüldü. A sabit v0.6, B dinamik v0.7. Doğrudan okuma koşu başına 100099,12 MiB’den 96295,5 MiB’ye düştü. Her iki yöntem 6.804 MiB uzman RAM’i kullandı. Toplam üretim hızı 1,523 ve 1,552 token/sn, ortalama koşu süresi 91,292 ve 89,096 sn oldu. Token kimlikleri ve sıralı uzman seçimleri eşleşti. Fiziksel disk sayacı toplanmadı. İki tekrar kalıcı bir hız farkını kanıtlamaz.

Ters sıralı B–A–A–B serisinde aynı istemler 96’şar adım sürdü. 768 adımda ortalama doğrudan okuma 167.832 MiB’den 162.130,5 MiB’ye, uzman RAM’i 7056 MiB’den 6804 MiB’ye düştü. Üretim hızları sırasıyla 1,466 ve 1,526 token/sn oldu. Her iki seride de sıralı uzman seçimleri ve tokenlar yöntemler arasında eşleşti. Her serinin yalnızca iki tekrarı vardır.

## Önceki sürümler

- **v0.2**, GPU önbelleğinde bulunmayan her uzmana kaç farklı kalibrasyon izinde ihtiyaç duyulduğunu sayar. Seçilen 1.024 uzmanın bitişik bellek aralıklarını RAM'de sabitler.
- **v0.3**, aynı uzmanları ilk kullanımda 252 MiB büyüklüğünde en fazla 32 RAM bloğuna yerleştirir. Verinin tamamı okunmadan bir dilim yeniden kullanıma açılmaz.

## Ölçüm sonuçları

[Anonim ölçümler](benchmarks/summary.json) tek RTX 4060 Ti 16 GB, 32 GB RAM ve NVMe depolama kullanılan bir sistemden alındı. Model kalitesi değerlendirilmedi.

| Aksi belirtilmedikçe kol başına ortalama | v0.2 | v0.3 |
| --- | ---: | ---: |
| Uzmanlara ayrılan RAM, MiB | 8.064 | 5.796 |
| Bağlam kurulumu, sn | 0,547 | 0,288 |
| Bağlam kurulumu dahil ilk token, sn | 13,43 | 15,27 |
| Doğrudan okuma, MiB | 96.351 | 102.131 |
| 16 adımlık blokların medyan süresinden hesaplanan token/sn | 1,244 | 1,259 |

Tek model yüklemesiyle B–A–A–B sırasıyla dört bağımsız bağlam kuruldu. Her bağlamda iki sentetik istemin ilk örneğinden sonra 16 ve 96 üretim adımı ölçüldü. Test aracı istemler arasında metin geçmişini temizler. Her kol öncesinde yalnız kendi sürecinin çalışma kümesini küçültür. Örneklenen token kimlikleri ve uzman erişim sıraları eşleşti. A kolundaki iki yavaş blok toplam hızı etkiledi. **v0.3 daha az RAM kullandı, ilk token daha geç geldi.** Kalıcı hız artışı doğrulanmadı. Fiziksel disk sayacı diğer süreçlerin okumalarını da kapsar.

Ayrı v0.2 deneyinde varsayılan tensör sırasına karşı kol başına dört kısa çalıştırma yapıldı. Okuma ve süre değerleri dört koşunun toplamıdır. Doğrudan okuma %26,8 azaldı, toplam süre %20,3 arttı. Bu toplamlar tek yükleme deneyinin ortalamalarıyla karşılaştırılamaz.

## Kurulum ve test

AZiL ile aynı üst dizinde llama.cpp adlı ayrı ve temiz bir [kaynak kopyası](https://github.com/ggml-org/llama.cpp/tree/4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009) kullanın. Hedef sürüm 4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009. VS 2022 x64 Developer PowerShell ve Python 3.11 ile AZiL kök dizininden çalışın. Önce 01, sonra 02 uygulanır. İkinci yama iki çalışma biçimini de destekler.

~~~powershell
$patches=(Resolve-Path ./patches).Path
git -C ../llama.cpp apply --check "$patches/01-expert-cache.patch"
git -C ../llama.cpp apply "$patches/01-expert-cache.patch"
git -C ../llama.cpp apply --check "$patches/02-packed-cache.patch"
git -C ../llama.cpp apply "$patches/02-packed-cache.patch"
python -B -m unittest discover -s tests -v
New-Item -ItemType Directory -Force scratch
Push-Location scratch
cl /EHsc /std:c++17 ../tests/cache.cpp
.\cache.exe
Pop-Location
~~~

Test için boş bir scratch dizini kullanın. Sahte donanım testi synthetic.txt ve invalid.txt dosyalarını oluşturur. Testler model gerektirmez. Yamalı llama.cpp paylaşımlı kütüphanelerini CUDA desteğiyle derleyin. src/benchmark.cpp dosyasını uyumlu başlıklarla llama, ggml, ggml-base ve Psapi kütüphanelerine bağlayın. Uyumlu DLL'leri yürütülebilir dosyanın yanında tutun.

## Yerel deney

Kendi uyumlu MCT1 kalibrasyon izlerinizi kullanın. Profil aracı güvenilir llama.cpp kopyasındaki simülasyon betiğini yükler. 43 katman, katman başına 256 uzman, token başına altı uzman ve 796 GPU yuvası bekler. Eşit sayıda izde görülen uzmanlarda küçük kimlik önce gelir. Çıktı dosyası önceden var olmamalıdır. Örnek, kaynak deposunun dışında ayrı bir yerel çalışma dizini kullanır ve yüzlerce GiB veri okuyabilir.

~~~powershell
python tools/make_profile.py ../llama.cpp ../local/profile.txt ../local/a.trace ../local/b.trace
$env:AZIL_EXPERT_PROFILE=(Resolve-Path ../local/profile.txt).Path
$env:AZIL_MOE_PIN_MAX_MIB='8064'
$env:LLAMA_MOE_CACHE_DIRECT_IO='1'
$env:LLAMA_MOE_CACHE_WARMUP='0'
Push-Location ../local
.\ab.exe .\model.gguf BAAB
Pop-Location
~~~

Deney için ayrı bir terminal oturumu kullanın. Araç A için AZIL_PACKED değerini 0, B için 1 yapar. Yerel uzman izleri oluşturur ve token kimliklerini ekrana basar. Bu kayıtları gizli tutun. Kalibrasyon verileri ve model depoya dahil edilmedi.

## v0.7 deneyi

Önce yukarıdaki 01 ve 02 yamalarını, sonra aşağıdaki 03 yamasını uygulayın. 03, v0.4–v0.7 değişikliklerini birlikte içerir. Yeni ve boş test klasörü kullanın. Komutlar geliştirici PowerShell oturumuna yöneliktir.

~~~powershell
git -C ../llama.cpp apply --check "$patches/03-demand-cache.patch"
git -C ../llama.cpp apply "$patches/03-demand-cache.patch"
New-Item -ItemType Directory scratch07
Push-Location scratch07
cl /EHsc /std:c++17 ../tests/cache_v07.cpp
.\cache_v07.exe
cl /EHsc /std:c++17 /I..\..\llama.cpp\src ../tests/read_policy.cpp
.\read_policy.exe
Pop-Location
~~~

Windows x64 ve CUDA ile ayrı bir paylaşımlı kütüphane derleyin. Motoru derlerken C++ için /DAZIL_TIMING kullanın. DLL bu sayede yeni deney aracının ihtiyaç duyduğu az_snapshot işlevini dışa aktarır. src/benchmark_v07.cpp dosyasını önceki araçla aynı kütüphanelerle ab07.exe olarak bağlayın. Önceki örneğin profil ve ortam değişkenlerini kullanın. Eşleşen DLL ve modelinizle yeni bir yerel çalışma klasöründe çalıştırın. İzler ve token kimlikleri gizli kalmalıdır.

~~~powershell
New-Item -ItemType Directory ../local/short07, ../local/long07
Push-Location ../local/short07
cmd /d /c "..\ab07.exe ..\model.gguf 5775 > events.txt 2> engine.log"
Pop-Location
Push-Location ../local/long07
cmd /d /c "..\ab07.exe ..\model.gguf 7557 long > events.txt 2> engine.log"
Pop-Location
python tools/check_ab.py ../llama.cpp ../local/short07 5775
python tools/check_ab.py ../llama.cpp ../local/long07 7557
~~~

5 sabit v0.6, 7 dinamik v0.7 seçer. İki kolda da AZIL_PACKED=1, AZIL_READ_POLICY=5 ve AZIL_DISK_BONUS=0 kullanılır. Araç yalnız 7 için AZIL_DYNAMIC=1 ayarlar. Günlükte AZ07 demand only satırını doğrulayın. Bu deney tek GPU, 43 katman, 256 uzman, 796 GPU yuvası ve geçerli 1.024 uzmanlık profil gerektirir. Başlangıç bütçesi için 8.064 MiB gerekir. Dinamik tahsis en fazla 27 adet 252 MiB bloktur. Sabit sürüm ihtiyaç halinde 32 bloğa çıkabilir.

Yerel iz simülasyonu için python tools/admission.py ../llama.cpp ../local/profile.txt ../local/a.trace komutunu kullanın. Çıktı kapasite, profil puanı, kabul eşiği ve ardından okuma, değiştirme, yerleşik uzman ve yeniden kullanılan kabul sayılarıdır. Simülasyon uzmanları bütün kabul eder. Gerçek motor dilimleri gruplar halinde işler. Tahmin ve ölçüm küçük farklar gösterebilir.

İki deney için yeni çalışma klasörleri kullanın. Her çalıştırma kendi modelini bir defa yükler. Kayıtlar özel kalır. Doğrulama aracı yerel izleri karşılaştırır ve yalnız toplam ölçümleri yazdırır. admission.py ayrıca aynı katmanın önceki seçiminden elde edilen aday sayısını ve sonraki ziyarette kaçının gerçekten eksik olduğunu gösterir. Motor spekülatif istek göndermez.

## Lisans

AZiL’in özgün katkıları [MIT Lisansı](LICENSE) kapsamında dağıtılır. Yama ve testlerin llama.cpp’den alınan bölümleri için [özgün MIT bildirimi](LICENSES/llama.cpp-MIT.txt) korunmuştur. Model ağırlıkları ve harici bağımlılıklar kendi lisanslarına tabidir. Atıflar ve lisans kapsamı için [NOTICE.md](NOTICE.md) dosyasına bakın.
