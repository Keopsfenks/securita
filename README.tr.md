# Securita

Mağaza kamera görüntülerinde poz (iskelet) tahmini ile şüpheli davranışları işaretleyen, açık kaynaklı bir Python projesi. Her uyarı bir insanın incelemesi için sunulur; sistem karar vermez ve "şüpheli davranış — incele" der, "hırsız" demez.

Tam dokümantasyon (İngilizce): [README.md](README.md)

## Özet

- Dosya, webcam veya RTSP kaynağındaki kişileri algılar, iskeletlerini çıkarır ve takip eder. Takip saniye cinsindendir: 1,5 sn'den (`rules.tracker_max_gap_s`) uzun eşleşmeyen iz düşürülür.
- Raf, kasa ve çıkış bölgelerine göre basit kurallarla puanlar (gövdeye gizleme, kasaya uğramadan çıkış, oyalanma).
- Uyarı anında kısa bir kesit kaydeder (önce H.264 `.mp4`, olmazsa VP8 `.webm`, en son `mp4v` `.mp4`), SQLite'a yazar, isteğe bağlı olarak Telegram'a gönderir. Yüz bulanıklaştırma varsayılan olarak kapalıdır; müşterilerin olduğu gerçek bir ortamda `storage.blur_faces: true` ile açın (açıkken yüz noktası bulunamayan kişide kutunun üst çeyreği bulanıklaştırılır).
- Gizleme ile başlayan bir olay (episode), kişi ne kadar gezinirse gezinsin çıkışta tek bir kayıt olarak `high` seviyesine yükseltilir; Telegram ikinci bir mesaj gönderir. Kesit hâlâ kaydediliyorsa uzatılır, kapanmışsa ikinci bir "yükseltme kesiti" kaydedilip uyarı sayfasında gösterilir.
- Yerel web paneliyle uyarılar "gerçek / yanlış alarm" olarak etiketlenir.
- Yüz tanıma yoktur. Kayıtlar varsayılan olarak 7 gün sonra silinir; `securita run` bunu başlangıçta ve çalışırken saatte bir (`storage.purge_interval_s`) uygular.

## Eşya tutma

Securita, bir bileğin raf bölgesine uzanmasından sonra kişinin ürün alıp almadığını tahmin eder. Model eğitimi ve nesne modeli yoktur; ürünün türü önemsizdir. El girişinin etrafındaki raf yaması, uzanmadan önce ve sonra karşılaştırılır (yama boyutu `rules.item_patch_scale` ile gövde yüksekliğine göre belirlenir ve raf bölgesinin içinde tutulur). Yama kapanmadığında `rules.item_settle_s` (varsayılan 2,0 sn) içinde okunur. Temiz bir okumada fark `rules.item_change_threshold` altındaysa ürün alınmamış sayılır: kişi eşya tutmuyordur ve gizleme hareketi uyarı üretmez. Okuma belirsizse kişi "tutuyor" sayılır. Raf okuması sürerken gelen bir gizleme hareketi, okuma sonuçlanana kadar (en çok `rules.item_settle_s` + 1 sn; sonra "tutuyor" sayılır) bekletilir ve ardından kendi zamanıyla değerlendirilir. Kasa ziyareti tutulan eşyayı temizler. Gizleme uyarısı yalnızca eşya tutulurken üretilir (`rules.require_item_for_concealment`); eşyayı çıkıştan önce rafa geri koymak çıkış uyarısını engeller. Sistem sabit kamera ve sabit ışık gerektirir; küçük ürünler yamayı yeterince değiştirmeyebilir (o zaman alınmamış sayılır ve gizleme uyarısı çıkmaz), başka bir yere konan ürün alma gibi okunur ve aynı rafta iki kişi varsa eylem yanlış kişiye atfedilebilir. Eşiği ayarlamak için `rules.item_debug_overlay: true` yapın, `securita run --config C --camera ID --show --debug` ile çalıştırın, rafa boş el uzanıp sonra tipik bir ürünü alıp geri koyun; her okuma `item read ... diff=<x.x> changed=...` olarak loglanır. `rules.item_change_threshold` değerini boş uzanmaların ve alışların farkları arasına koyun. Özellik `rules.item_detection: false` ile kapatılır; iki ayarı aynı kayıtlarda `securita eval` ile karşılaştırabilirsiniz (ayrıntılar İngilizce README'nin Evaluation bölümünde).

## Hızlı başlangıç

```bash
uv sync
uv run securita zones --config config/example.yaml --camera demo
uv run securita run   --config config/example.yaml --camera demo
uv run securita web   --config config/example.yaml     # http://127.0.0.1:8000
```

Docker ile (kendi `data/demo.mp4` dosyanızı koyduktan sonra):

```bash
docker compose up --build
```

## Etik ve yasal not

- Yanlış alarm kaçınılmazdır (ürünü cebine koyup kasada ödeyen müşteri de aynı deseni üretir). Uyarı kanıt ya da suçlama değildir; son kararı insan verir.
- KVKK aydınlatma yükümlülüğü, mağaza sahibinin yazılı izni, görünür bilgilendirme yazısı ve kısa saklama süresi sizin sorumluluğunuzdadır. Görüntüler yerelde kalmalı ve repoya eklenmemelidir. Bu hukuki tavsiye değildir.
- Web paneli kimlik doğrulaması ve CSRF koruması içermez; yalnızca varsayılan `127.0.0.1` adresinde güvenlidir.
- Panel HTMX'i CDN'den (unpkg.com) yükler; internet yoksa liste ve kesitler çalışır, geri bildirim düz form gönderimiyle yine kaydedilir ama sayfa yerinde güncellenmez.

Lisans: Apache-2.0
