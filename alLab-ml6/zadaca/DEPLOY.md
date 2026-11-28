# Objava chatbota za lične dokumente u Tuzli

## Lokalna provjera

Iz foldera `alLab-ml6/zadaca` pokreni:

```powershell
python -m pip install -r requirements.txt
python eval.py
python -m streamlit run app.py
```

Evaluacija ima 10 pitanja i cilj od najmanje 8 tačnih odgovora. Lokalni način
pretražuje postojeći folder `data/` i radi bez API ključa.

## Streamlit Community Cloud

1. U Git GUI-ju dodaj cijeli folder `alLab-ml6/zadaca/` u commit i pošalji ga
   na GitHub. Uključi sadržaj foldera `data/` i predloške `.env.example` i
   `.streamlit/secrets.toml.example`. Pravi `.env` i `secrets.toml` ostaju lokalno.
2. U aplikaciji Streamlit Community Cloud odaberi **Create app**, svoj GitHub
   repozitorij i granu koja sadrži commit.
3. U **Main file path** upiši `alLab-ml6/zadaca/app.py`. Ako si sadržaj zadaće
   stavila u korijen zasebnog repozitorija, upiši `app.py`.
4. Klikni **Deploy**. Po želji uključi OpenAI tako što ćeš u **Advanced
   settings → Secrets** unijeti vrijednosti iz predloška
   `.streamlit/secrets.toml.example` sa svojim ključem. Na javnoj aplikaciji
   posjetioci tada mogu koristiti opciju OpenAI odgovora na tvoj račun.
5. Otvori javni link u privatnom prozoru i provjeri odgovor i poveznicu na izvor.

[Službene Streamlit upute za objavu](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Pitanja za demo

- Gdje mogu podići gotovu ličnu kartu?
- Kako mijenjam vozačku zbog promjene prezimena?
- Koliko košta mjesečna autobuska karta u Tuzli?

Pokaži službeni izvor uz prva dva odgovora i odgovor za pitanje izvan baze.
Prikaži rezultat evaluacije i pripremi javni link.
