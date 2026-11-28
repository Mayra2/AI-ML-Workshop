# Lični dokumenti u Tuzli

Pokreni `python chatbot.py` iz ovog foldera. Potreban je Python 3.10 ili noviji.

Pitaj npr. „Gdje mogu podići gotovu ličnu kartu?“, „Šta trebam za zamjenu
vozačke zbog promjene prezimena?“ ili „Kako da provjerim je li dokument spreman?“.
Razgovor završi unosom `izlaz`.

Chatbot pretražuje lokalnu Markdown bazu i prikazuje pronađenu uputu uz službeni
izvor. Pretraga radi i bez dijakritike, a kratko potpitanje može naslijediti vrstu
dokumenta iz prethodnog odgovora. Upute su provjerene 27.11.2026.

## Streamlit i evaluacija

Iz ovog foldera pokreni:

```powershell
python -m pip install -r requirements.txt
python eval.py
python -m streamlit run app.py
```

Testni skup `test_set.json` ima 10 pitanja, uključujući dva izvan baze.
Opcionalni OpenAI način lokalno koristi `.env` napravljen iz `.env.example`.
Za javnu objavu pogledaj [DEPLOY.md](DEPLOY.md).
