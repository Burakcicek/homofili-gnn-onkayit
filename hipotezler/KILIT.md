# KİLİT — K4 ön-kayıt ve öngörücü sha256 kaydı (ANALIZ-PLANI §8-3)

*Bu dosya yalnız EKLENİR (append-only). Satırlar silinmez/düzeltilmez; düzeltme yeni satırla yapılır.
Hesap: PowerShell `Get-FileHash -Algorithm SHA256`. Saat: yerel (+03:00).*

## A. İlk satırlar — ilk F3 koşumundan ÖNCE (2026-10-19 15:19:39 +03:00, deney-yurutucu K4b Tur 1)

Bu andan sonra aşağıdaki dosyalar DEĞİŞMEZ. Değişirse kart kararları geçersizdir (İNCELE).

| Dosya | sha256 | bayt | mtime |
|---|---|---|---|
| hipotezler/ANALIZ-PLANI.md | bdf5aba66f64f006a53dd4048d10a407363c3e5024cf851030e55aa7b9addaa4 | 21271 | 2026-10-19 15:12:18 |
| hipotezler/H01.md | d80f6ce686c62acfd74063ac96625168670140c8355d00c87fb29488c60bed42 | 5737 | 2026-10-15 00:16:21 |
| hipotezler/H02.md | e6cb742fb300f99836ce3dc4df68cac886de6e2e565678457390fe41ac57d613 | 7577 | 2026-10-19 15:12:58 |
| hipotezler/H03.md | 80ef590a73d653d299c97cd34cf6645d9c9dc72a1d389776c59b2dfb9ef64a37 | 6826 | 2026-10-19 15:13:35 |
| hipotezler/H04.md | c69ee13863de79d540f56049f4642111f8103978c404c297e81f052a6311733e | 5478 | 2026-10-19 15:14:02 |
| hipotezler/H05.md | 680a6691dd9276fae112be31e7955e99bb7c2ca6af2a2055226f172784252f20 | 6388 | 2026-10-19 15:15:18 |
| hipotezler/H06.md | 06d4aa62e38239a64d5bfa4ca5bf732f79de6d02290a54d356d75d78e9729a59 | 5704 | 2026-10-19 15:15:56 |
| sonuclar/hata-analizi/delta_graf.csv (hedef, graf düzeyi) | e2ec2fb48f28c440d77ca02a1131179521b6eb3bbb9d67c10e9cffee729c26b3 | 13470 | 2026-10-19 14:58:51 |
| sonuclar/olculer_tam.csv (rakip, tam mod) | 9cf51f0099c54f2d8525b3bf570e73d66ea58727c49d56bbaaed63e51cd1d2c3 | 12628 | 2026-10-14 23:18:22 |
| sonuclar/olculer_train.csv (rakip, train mod) | b26773c64c172c83c47eeeed676db282a65cf95b02bed6bf0b10814a0b8574fb | 114484 | 2026-10-14 23:49:43 |

Ek (planın zorunlu listesinde yok; §7-c split-düzeyi hedefi, §7-a altkümeler ve rakip kodu bütünlüğü için):

| Dosya | sha256 | bayt | mtime |
|---|---|---|---|
| sonuclar/hata-analizi/delta_split.csv (hedef, split düzeyi; §7-c) | f364610b520770b54037291753370544322e9b7aca138b244cf9369bf9f640ac | 38778 | 2026-10-19 14:58:45 |
| sonuclar/hata-analizi/ozet.json (alt_kumeler, gnn_secim) | bcb1dca663096bb5506d7b6071768bea3f53b6236d4538a993f9c10ac6b0a5d7 | 12779 | 2026-10-19 15:00:25 |
| scripts/homofili_olculer.py (rakip; içe aktarılır, değişmez) | 78476926a786c5da4156ad179782bd7bb10c5e5cc557d04bf537f2eb2bde914a | 17761 | 2026-10-14 23:44:04 |
| scripts/veri_yukle.py (yükleyici; değişmez) | 797a8020dc3bf43dfe3f973d577863869e529b7bdf4bf1b3f6ec77292ae7697f | 22310 | 2026-10-14 22:03:07 |
| scripts/hata_analizi.py (K3.5 kaynağı) | 662ab74951309c5f1f705bac56c7d360e7bac9320bcacce422e41cad22c93f8e | 31540 | 2026-10-19 14:58:43 |

## B. Analiz betiği ve öngörücüler (sıra: öngörücü CSV → bu kayıt → karar.py)

| Zaman | Dosya | sha256 | Not |
|---|---|---|---|
| 2026-10-19 15:23:37 | varyantlar/_analiz/karar.py (duman §8-4 GEÇTİ: sonuclar/karar_duman.json) | 1755439656d32ebe053ba9a429ea6e7bbe22f44bf3f74db2fb2887bf807290bd | analiz betiği; yeni öngörücüden önce |
| 2026-10-19 15:29:31 | varyantlar/_analiz/permutasyon.py | f3681a7ae7126a79d39eb7b4b34f51c17d21d29817a985119f6934faa408e082 | §8-1/§8-2 yardımcı |
| 2026-10-19 15:29:31 | varyantlar/H01-cpm-surekli/donustur.py | 07016902f9fac8021d047e3360b7bff74e0b0cc138c47724fa8dc6ff0785bc98 | H01 betiği |
| 2026-10-19 15:28:41 | sonuclar/ongorucu_H01.csv (run 20261019-152841_H01-cpm-surekli_s0) | af172c6ff7898876a42e99a87b72a15c73ecf0afead7016f16a168e56d573268 | H01 öngörücü; §8-5 ikinci koşum aynı sha256 |
| 2026-10-19 15:29:31 | varyantlar/H03-kalan-pay/donustur.py | 39b3cc70cd8fd20508242f67a2ff1a45b1c7a43741532178e5a15b0fccacc230 | H03 betiği |
| 2026-10-19 15:28:54 | sonuclar/ongorucu_H03.csv (run 20261019-152842_H03-kalan-pay_s0) | 5719dff019cfb06d1f89c3cacae18b6e7c61970806a3083ed6c6dbdd879f15b3 | H03 öngörücü; §8-5 ikinci koşum aynı sha256 |
| 2026-10-19 15:29:31 | varyantlar/H02-ego-ayrik-cpm/hesapla.py | 9e2a92a3bb56afc476ae3dc7b6691623abfe9fa767f4cbb1c68f47fd65756abd | H02 betiği (koşum öncesi) |

## A2. Kart ön-kayıt bölümü kilidi (2026-10-19 15:37:15 +03:00; ek kayıt)

Kartların "Sonuç" bölümü tasarım gereği koşumdan SONRA doldurulur; bu yüzden §A'daki tam-dosya sha256'sı Sonuç
doldurulunca değişir. Bütünlük ölçütü: dosyanın başından "## Sonuç" başlık satırının sonuna kadar olan baytların
(ön-kayıt bölümü) sha256'sı. H01 ve H03 için: mevcut ön-kayıt bölümü + orijinal yer tutucu Sonuç satırları (LF)
yeniden kurulunca §A'daki tam-dosya sha256'sı birebir elde edildi (yalnız Sonuç bölümü değişti; doğrulama
deney-yurutucu tarafından, 15:37:15). `karar.py` kart dosyalarını bu tabloya göre denetler.

| Kart ön-kayıt bölümü | sha256 (baş → "## Sonuç" satırı dahil) | bayt |
|---|---|---|
| hipotezler/H01.md#on-kayit | 102f3788500474c54ab40692aba6c0a7f028d1049669bc3c995eb4eeac63d00f | 5438 |
| hipotezler/H02.md#on-kayit | a56f1f2d6790444d524a19a7fab097d81ee8de02acddd782580f0750823b9cf3 | 7253 |
| hipotezler/H03.md#on-kayit | c4d4b6a81b34c925a2618234865c5d804ddac826c31295967451e1934d99e9b3 | 6497 |
| hipotezler/H04.md#on-kayit | 13dc0e13f5fba561aabe18c9912eb3d9dab84f21fba47ac81f10b58ebc57d45d | 5169 |
| hipotezler/H05.md#on-kayit | a64fac51431c21cd62c887797b1575deab4ae19080cdbc0840cba499bf5dd43f | 6080 |
| hipotezler/H06.md#on-kayit | 8746ab50a38586d38ba52987df5a32040353e483f2b85856774606fc3cf0c330 | 5400 |

## B2. Analiz betiği ve öngörücüler (devam)

| Zaman | Dosya | sha256 | Not |
|---|---|---|---|
| 2026-10-19 15:38:00 | varyantlar/_analiz/karar.py v2 (yalnız kilit denetimi §A2 ön-kayıt bölümüne göre; hesap aynı; duman §8-4 yeniden GEÇTİ) | 0ff02689d76c8fd11f4bb63e02f6c6e14b5391601979d255a1fd31043909d358 | H01/H03 kararları bu sürümle yeniden üretilecek |
| 2026-10-19 15:40:51 | sonuclar/ongorucu_H02.csv (run 20261019-152833_H02-ego-ayrik-cpm_s0, 190 görev, 712 s) | ed758b5355bd6bafd2e3cbea30095801ca9ee7b3a3889fa1667593065be480cc | H02 öngörücü; betik sha256 9e2a92a3bb56afc476ae3dc7b6691623abfe9fa767f4cbb1c68f47fd65756abd (koşum öncesi kayıtla aynı) |
| 2026-10-19 15:58:52 | varyantlar/H04-cogunluk-homofili/hesapla.py | 723e89e03dbb30c2ff6fa37ad7dbb0262e077ca67329c43f87dd6d77eae214cb | H04 betiği (öngörücü koşumunda kullanılan sürüm; değişmedi) |
| 2026-10-19 15:58:01 | sonuclar/ongorucu_H04.csv (run 20261019-155753_H04-cogunluk-homofili_s0, 105 graf-split, 2.7 s) | 143f1dd91546fd8fd9aaab85eea7c1d34e068d877e692e496208f2d8073a28cf | H04 öngörücü; §8-5 ikinci koşum (20261019-155819_H04-tekrar_s0) aynı sha256 |
| 2026-10-19 15:58:52 | sonuclar/permutasyon_H04.json (run 20261019-155828_H04-permutasyon_s20261019) | 5092df2565e413457a857ef2854a9ead0054699193e63bf48d81aabfab505e9c | §8-1 GEÇTİ (roman-empire, cora: val∪test ve train-dışı bit-bit aynı; train değişti), §8-2 temiz |
| 2026-10-19 16:07:50 | varyantlar/_analiz/karar.py v3 (yalnız kilit_denetle sıkılaştırıldı: silinmiş kilitli dosya = "SİLİNMİŞ" sorunu, eskiden atlanıyordu; hesap aynı; duman §8-4 yeniden GEÇTİ; negatif test: ozet.json geçici yeniden adlandırılınca sorun üretti, geri adlandırıldı, sha değişmedi) | 74648289af284cba2948d9e6c5946add9894521f1e489b9f84511e2a5a7cfa7d | karar_H01–H04.json v2 ile üretildi (hesap özdeş); bundan sonraki koşumlar v3 |

## A3. §A2 köprüsü yer tutucu arşivi (2026-10-19 16:07:50 +03:00; deney-yurutucu K4b Tur 2, tahlil-tur1 §2.4-1 üzerine)

Arşiv: `hipotezler/_kilit_kopru/<kart>_sonuc_yer_tutucu.txt` = kartın "## Sonuç" başlık satırından SONRAKİ orijinal baytlar.
Doğrulama: ön-kayıt bölümü (§A2) + arşiv baytları → §A tam-dosya sha256'sı.

| Arşiv dosyası (kart) | sha256 | bayt | §A ile eşleşme |
|---|---|---|---|
| hipotezler/_kilit_kopru/H04_sonuc_yer_tutucu.txt (H04) | ce78667d89bb58a9a3b80bcd1f2291f3640fd1e02f19ad1e050f56b2524e6ebd | 309 | EVET (Sonuç doldurulmadan önce oturumda görülen metinle yeniden kuruldu; c69ee138…) |
| hipotezler/_kilit_kopru/H05_sonuc_yer_tutucu.txt (H05) | 610b6c939457329bd1efcfabe8a39f04dc87b467442e9de3edef6a42ddbdf04a | 308 | EVET (dosya doldurulmadan önce kopyalandı; 680a6691…) |
| hipotezler/_kilit_kopru/H06_sonuc_yer_tutucu.txt (H06) | 90c847875086b5124f2cf9266b8977b743a14478e889f50d0c4da588bd4cde94 | 304 | EVET (kart koşulmadı, dosya hâlâ özgün; 06d4aa62…) |
| H01, H02, H03 | — | gerekli 299 / 324 / 329 | **BULUNAMADI.** Tur 1'de kullanılan yer tutucu metin kaydedilmemiş; proje ve geçici dizinlerde §A sha'lı kopya yok (1187 aday dosya tarandı); şablon (`templates/hipotez-karti.md`, 247 bayt), H04/H05/H06 yer tutucuları ve CRLF/sonsatır varyantları H01'i üretmedi. Bu üç kart için §A ↔ §A2 köprüsü bağımsız olarak doğrulanamaz; bütünlük kanıtı §A2 ön-kayıt bölümü sha'sı (kararlar ondan bağımsız: plan tanımları) |
| 2026-10-19 16:23:15 | varyantlar/H02-ablasyon/ablasyon.py (F5 betimsel; duman: H02 cpm_phi ve rakip cpm ile bit-bit aynı) | 8346a63f5849df410f57bd70a289da5e83ce2993c9d69c46e15c1f9a0af8d32f | H02 ablasyon (i)–(ii) betiği |
| 2026-10-19 16:23:15 | sonuclar/ongorucu_H02abl.csv (run 20261019-160914_H02-ablasyon_s0, 105 görev, 825 s) | 7b98813582e8fb22a716b438868296c639d9f521d44c4c4ae11857188a28376f | H02 ablasyon öngörücüleri (F5; karara girmez) |
| 2026-10-19 16:23:15 | varyantlar/_analiz/h02_ablasyon_tahlil.py | 851f0388d4fdbc48e906350f219177004f6e9799738d583fed29597fe50b59ae | ablasyon betimsel özeti (karar.py analiz() çekirdeği; karar/Holm yok) |
| 2026-10-19 19:32:57 | varyantlar/H05-planetoid-602020/kos.py | acb3a59844bcc5766f2cd0b2e946a43509162bec651208a1d49e59eb8c5e9814 | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | kuyruk/h05-planetoid.beklenti.json | f2ae055acc7e623c9c574e9e8b35c98d1c43b60d1e79c3a4c66257ff5277c30c | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | varyantlar/H05-planetoid-602020/olcu.py | 093e9ded9e16714b9f748a6e805a01084c6b38da17ea7f8b0c29f119fcc91bbb | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | sonuclar/olculer_train_H05.csv | 6e20b4952562234a5e9c196581fd70e67b205fe3515396df8561ef92a1bffbd8 | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | sonuclar/ongorucu_F3_H05.csv | 84d2ff2dd333beb1dbaddd49adfb2e327f0126ec902c1601629b9654f7cf5070 | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | varyantlar/_analiz/h05_tahlil.py | 2b0049c154d4f8ab9899543c32f662b86f9baa65733d3777787d8f2f78b1df69 | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | sonuclar/delta_graf_H05.csv | 2b40f2604f7d88f0e857f1e8aeb68ca82df4dec47c9488d4b8efa08680874b5f | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | sonuclar/h05_sonuc.json | 2cc44fdd1fae1e519bad6830a3f3e07da5e9beb735055a5785d39ac1e05f9c0d | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |
| 2026-10-19 19:32:57 | sonuclar/permutasyon_H02abl.json | e03c20d6b742e8482f869188dd6ca32fd9e57ddb7b1ceaac58164973406c84f3 | H05 (F4) / F5 kayıt; ön-kayıt değil, köken kaydı |

## C. K5 test kilidi (2026-10-19 19:41:40) ve K6 öncesi D5 (şef, append-only)

| Dosya | sha256 |
|---|---|
| `varyantlar/_analiz/k5_test_kilidi.py` | be2f9bfc8856711b22ac4afa0968d8683b49b69523560e34c40fc7510fa1ee22 |
| `sonuclar/karar_H01_K5test.json` | 4135191ee44b8950169a3520b16854d7dc77b0f5bcba6a41cdf0fb62396e81ae |
| `sonuclar/karar_H02_K5test.json` | 830a97f0186e44c29a56ab189fec9fb5e09af3b0c67fefdd2d437f786512b8e4 |
| `sonuclar/karar_H03_K5test.json` | 07e5eaa6662a352c7edab556dd7e70c3fcc9af485725aa3524306ec8748aa607 |
| `sonuclar/karar_H04_K5test.json` | d11039c2fee89518e897e945fd0c9c372eae6a9cd65921d474eac225b41682ac |
| `sonuclar/k5_test_ozet.json` | 8b9f975362e6471d5bf8971db5c6907eda3391ed3c2d59874a87ace05f60a4cc |
| `sonuclar/ongorucu_H02abl_H05.csv` | 2f52b8a48ded5ef60f12be505aec470ac543ae7a5ccf01c864799a90258dfa82 |
| `sonuclar/k5_abl_i_denetim.json` | 2a97e3343798ca880aad77ad87bdafaa28cb3bab47d1d141add24baacbad33e4 |
| `varyantlar/_analiz/k6_ablasyon_tablo.py` | e0f22d4f7ebb4123883937cf37e9b471cb995e1ea4262cddef5a1b8ca207d601 |
| `sonuclar/ablasyon.csv` | 742c45c1e5ba5e1597531081f2e51b115fe10b396656fb7c01fe8bb4305ecf77 |

## D. K6 hakem revizyonu tur 1 — CPU tahlili (Aile-K betimsel; karar üretmez) (2026-10-20 07:01:53 +03:00, deney-tahlilci, append-only)

Plan dışı betimsel analizler (M6, M5, M3, M1, B2). Kilitli dosyalar değiştirilmedi; her betik `kilit_denetle()` ile başlar.
Satır biçimi bilerek `| dosya | sha256 | not |` (bayt sütunu yok): `kilit_denetle` regex'i bu satırları kilitli dosya saymaz.

| Dosya | sha256 | Not |
|---|---|---|
| `varyantlar/_analiz/k6_hakem_b2_simetri.py` | 8736d55cc787ea29ea0c41e125a815f25e56bdf1279ab43fabd42de688d972f0 | betik; K6 hakem tur 1 |
| `varyantlar/_analiz/k6_hakem_m1_mde.py` | aebd09aede7a38995518c131f29819d8210cc29cefd5d1ceb73c0fe3cea0b5f8 | betik; K6 hakem tur 1 |
| `varyantlar/_analiz/k6_hakem_m3_plasebo.py` | 53e3bb62ae046d6ed482a13274ffb5503bf2b652b016f2bcdd5fdf61e0237b1d | betik; K6 hakem tur 1 |
| `varyantlar/_analiz/k6_hakem_m5_2x2.py` | aafb958662fabefa5f0d9d758ea0a82be1c4ab4b956796b304ab8092cad2fe3c | betik; K6 hakem tur 1 |
| `varyantlar/_analiz/k6_hakem_m6_kosul.py` | b7bbd10861ec7f84c4d16864e4c7a2eaae3112b8fefac58d847fed3546dd757f | betik; K6 hakem tur 1 |
| `varyantlar/_analiz/k6_hakem_m6_tahlil.py` | 83cf2363699692523ff2fa0f0f039ff0958cb0cb44e4eea7f801c31cc1e80ac6 | betik; K6 hakem tur 1 |
| `varyantlar/_analiz/k6_hakem_m6_varyant.py` | 1a13ac16698f892d6629ac0fc8b37783511fadf2a47aef7c704078e4ff5a4a62 | betik; K6 hakem tur 1 |
| `sonuclar/k6_hakem/b2_luan_karsilastirma.csv` | b8b3579915583b497798f269616c80e9d74c5d00fb13846f1bb930c41acc588e | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/b2_simetri.csv` | b719386f50657f959c256bdec3902fa1ad7c3ed84f10845ae32a982a6659521e | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/b2_simetri.json` | 8fa8e7cc2e9790d53a786967d3792ffbfa438240234845e9ba9c4dbb1c32d8c4 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/k6-hakem-tahlil.md` | eba9f9b558b400293a0d174b9cb9dc8b5b534899d1e14b4029b5e7e933d10139 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m1_guc_izgara.csv` | c8a93933a89b3f8a0db02bdb75c264eb4e299b2b2cfe6ec2eda5d553777fc208 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m1_mde.json` | b6d3f8cc73cfbe7ef70ffeced9fcd20a3249a371913634cabc98340f4ce928f4 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m3_plasebo.json` | 7bc818e631add562003255eeaac7c3956ecd6c8c7923411cc70350c750c75c68 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m3_plasebo_olcu.csv` | 0b78334c264d130a6bdd2e6d56b08546d22439c48824462be1e6432eff4b17f4 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m5_2x2.json` | b8003bb7d0d7b8d89d4b044ec20de84fa81d02ba34886274757948c3b363c181 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_duman.json` | 8fcaf6c1f8455132a1bf6daa58a2bb2f397ed492cd0c31ecc09f37081fa44d2c | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_graf_tablo.csv` | c08f57169edf2f4ae6c487b3b003251d62f756a43e33f3b6230d91bf210e13da | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_kosul.csv` | 095d656ec9053a0c2c338d0fa1b4ce3d3aa7586b6c83595ce9b2efae78564de6 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_kosul_ozet.json` | f27edf5e745c3efdb9d96333776dc51dd932bddd95b0cb08eab95f789787d3de | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_kosum.log` | 9a8c4dccd7e6e8fedd8a6c02d2d3fb4601579d4e00ab7afee281b030256cd7eb | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_ongorucu.csv` | 8b784dbb5fb80523f4ebc2b3872673dffc0c8623224227ff184d8f0e8a05182f | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_rho_tablo.csv` | 1a08db1cdc2385483f8be73ca2d699a97a919ce40353f6d16bb04c7feb4ee221 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_sayac.json` | 43a02ddce5485df8ba79048c95d8d4d78ce659c24c6c7f2df00ed4ecc3525ecc | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_tahlil.json` | 004fc7978f5d7997d3710faec3343a26b2b8051e69fb813127c9c92ca9758a14 | çıktı; K6 hakem tur 1 |
| `sonuclar/k6_hakem/m6_varyant_split.csv` | 00e9f485915354e9f6735491ca2a4282414095d33e44c68283f9f5ef54221d2c | çıktı; K6 hakem tur 1 |
