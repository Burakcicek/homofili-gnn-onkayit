# varyantlar/

Ön-kayıtlı hipotez kartlarının, ablasyonların ve istatistiksel karar/denetim betiklerinin kodları (`rakip/` koduna dokunulmadan ayrı tutulmuştur).

| Klasör | İçerik |
|---|---|
| `H01-cpm-surekli/` | Sürekli doğruluk farkı temelli CPM öngörücüsü. |
| `H02-ego-ayrik-cpm/` | Ego ve derece-normalize komşu bloklarını ayıran CPM: $[X \| D^{-1}AX]$. |
| `H03-kalan-pay/` | Kalan-pay düzeltmeli eğitim etiketli $h_{\mathrm{adj}}$ öngörücüsü. |
| `H04-cogunluk-homofili/` | Çoğunluk komşu homofilisi $P(h_v > 0.5)$ öngörücüsü. |
| `H05-planetoid-602020/` | Planetoid `%60/20/20` protokol duyarlılığı koşum ve ölçü betikleri. |
| `H02-ablasyon/` | Aile-K $2\times 2$ ablasyon merdiveni (`[X‖AX]`, `D⁻¹AX`) ve permütasyon testi. |
| `_analiz/` | `karar.py` (K4 doğrulayıcı karar), `k5_test_kilidi.py` (K5 tek açılış), `k5_abl_i_denetim.py` (şüpheci denetim), MDE/plasebo/$\alpha$-taraması betikleri. |

