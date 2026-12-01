# Securita

Mağaza kamera görüntülerinde poz (iskelet) tahmini ile şüpheli davranışları işaretleyen, açık kaynaklı bir Python projesi. Her uyarı bir insanın incelemesi için sunulur; sistem karar vermez ve "şüpheli davranış — incele" der, "hırsız" demez.

Tam dokümantasyon (İngilizce): [README.md](README.md)

## Özet

- Dosya, webcam veya RTSP kaynağındaki kişileri algılar, iskeletlerini çıkarır ve takip eder.
- Raf, kasa ve çıkış bölgelerine göre basit kurallarla puanlar (gövdeye gizleme, kasaya uğramadan çıkış, oyalanma).
- Uyarı anında yüzleri bulanıklaştırılmış kısa bir kesit kaydeder, SQLite'a yazar, isteğe bağlı olarak Telegram'a gönderir.
- Yerel web paneliyle uyarılar "gerçek / yanlış alarm" olarak etiketlenir.
- Yüz tanıma yoktur. Kayıtlar varsayılan olarak 7 gün sonra silinir.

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

Lisans: Apache-2.0
