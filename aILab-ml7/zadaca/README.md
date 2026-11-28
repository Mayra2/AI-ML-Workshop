# Lični dokumenti u Tuzli — radionica 7

Pokreni iz ovog foldera:

```powershell
python -m pip install -r ../requirements.txt
python -m streamlit run app.py
python eval.py
```

Chat pamti historiju, prikazuje službene izvore i omogućava novi razgovor.
Bazu uputa dijeli s projektom iz radionice 6. Lokalni način rada i evaluacija
rade bez API ključa. Evaluacija na deset pitanja provjerava pronađeni dokument
i očekivane činjenice u prikazanoj uputi. Cilj je 8/10.

Za opcionalni generisani odgovor kopiraj `../.env.example` u `.env`, postavi
`OPENAI_API_KEY` i u aplikaciji uključi OpenAI odgovor. Ovaj način šalje
pitanje i pronađenu uputu OpenAI API-ju. Evaluacija iz ovog foldera mjeri
lokalni način rada.
