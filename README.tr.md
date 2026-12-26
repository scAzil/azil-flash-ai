# AZiL Flash AI

[English](README.md) · [Türkçe](README.tr.md)

AZiL, ağırlıkları RAM ve VRAM kapasitesini aşan bir uzmanlar karışımı modelini tek GPU ile çalıştırırken diskten okunan veriyi azaltmayı araştırır. Yamalar Windows x64 üzerinde **llama.cpp b13709** ve DeepSeek V4 Flash Q2_K_S ağırlık düzeniyle sınandı. Uzman seçimi, kuantizasyon ve model ağırlıkları korunur.

## İki yöntem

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

## Lisans

AZiL’in özgün katkıları [MIT Lisansı](LICENSE) kapsamında dağıtılır. Yama ve testlerin llama.cpp’den alınan bölümleri için [özgün MIT bildirimi](LICENSES/llama.cpp-MIT.txt) korunmuştur. Model ağırlıkları ve harici bağımlılıklar kendi lisanslarına tabidir. Atıflar ve lisans kapsamı için [NOTICE.md](NOTICE.md) dosyasına bakın.
