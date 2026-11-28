# Vodič kroz AI/ML radionice

Ovaj repozitorij prati put od rada s tabelom do chatbota koji odgovara iz dokumenata. Najvažnije je razumjeti šta ulazi u svaki korak, šta izlazi i kako provjeriti rezultat. Popunjen notebook nije isto što i usvojeno znanje: znanje provjeravaš tako što sličan primjer riješiš bez gledanja.

Detaljno čitanje koda nalazi se u [PRIRUCNIK_RED_PO_RED.md](PRIRUCNIK_RED_PO_RED.md). Tamo su sve kodne ćelije iz deset notebookova i `rag.py`, u izvornom redoslijedu, s brojevima linija i objašnjenjima. Brojevi ćelija su redni brojevi svih ćelija u datoteci, počevši od 1; nisu brojevi izvršavanja `In [n]`.

## Kako čitati notebook

Notebook ima tekstualne ćelije i kodne ćelije. Tekst objašnjava cilj; kod mijenja stanje Python procesa, a rezultat se prikazuje ispod ćelije. Ćelije uče jedna na drugu: `df.head()` radi tek nakon što je `df` napravljen. Ako pokreneš ćelije pogrešnim redom, možeš dobiti grešku ili koristiti stare vrijednosti.

Prilikom samostalnog rada koristi **Restart Kernel → Run All**. Tako provjeravaš da notebook zaista radi od početka. `In [12]` označava dvanaesto izvršavanje u trenutnom procesu, a ne dvanaestu ćeliju dokumenta.

```python
df['cijena_m2'] = df['cijena_km_clean'] / df['kvadratura_clean']
```

- `df` je tabela, odnosno pandas DataFrame.
- `df['cijena_km_clean']` izdvaja jednu kolonu kao Series.
- `/` dijeli vrijednosti red po red; ne pišemo ručnu petlju.
- `=` rezultat sprema u kolonu `cijena_m2`, koju kreira ako ne postoji.
- Ako su cijene u KM i površine u m², rezultat je u KM/m².
- Prije dijeljenja treba provjeriti nedostajuće vrijednosti i površinu 0.

Na isti način čitaj svaku naredbu: **ulaz → operacija → izlaz → provjera**.

## 1. NumPy, linearna algebra i pandas

Datoteka: [Uvod_numpy-linalg-pandas-uvod.ipynb](aILab-ml1/Uvod_numpy-linalg-pandas-uvod.ipynb).

### NumPy: brojevi u nizovima

```python
import numpy as np
a = np.array([5, 10, 15, 20, 25])
print(a[2])
a[1] = 100
print(a[:3])
print(a[1:4])
```

1. `import` učitava biblioteku, a `as np` daje joj kratko ime.
2. `np.array` pravi numerički niz. Python lista i NumPy niz nisu isti tip: niz podržava brze račune nad svim elementima.
3. Indeksi počinju od nule: `a[2]` je treći element, 15.
4. `a[1] = 100` mijenja drugi element postojećeg niza.
5. `a[:3]` uzima indekse 0, 1 i 2, dakle `[5, 100, 15]`.
6. `a[1:4]` uzima indekse 1, 2 i 3. Desna granica se ne uključuje.

`shape` je oblik niza, `ndim` broj dimenzija, a `dtype` tip elemenata. Za matricu oblika `(3, 3)` imamo tri reda i tri kolone. `m[1, :]` je drugi red; `m[:, 2]` je treća kolona.

```python
a = np.array([3, 7, 2, 9, 12, 4])
maska = (a > 5) & (a < 10)
rezultat = a[maska]
```

Poređenja prave niz `True`/`False` vrijednosti. `&` spaja uslove po elementima; zagrade su potrebne. Indeksiranje maskom ostavlja samo elemente za koje je uslov tačan: 7 i 9. Python `and` ne zamjenjuje NumPy `&`.

`a * 10` množi svaki element. `sum`, `mean`, `min`, `max` i `std` sažimaju niz. Za matricu `mean(axis=0)` računa prosjeke kolona, a `mean(axis=1)` prosjeke redova.

### Linearna algebra: kako model računa

Skalarni proizvod `u @ v` množi odgovarajuće elemente vektora i sabira ih. Ako je `u = [2, 3]`, a `v = [10, 20]`, rezultat je `2×10 + 3×20 = 80`.

`A @ x` primjenjuje takav račun na svaki red matrice. To je osnova modela koji za mnogo primjera računa `X @ w + b`: `X` sadrži ulazne osobine, `w` težine, a `b` slobodni član. `A * B` i `A @ B` nisu ista operacija: prvo je množenje po elementima, drugo matrično množenje.

Transponovanje `.T` zamjenjuje redove i kolone. Inverz postoji samo za neke kvadratne matrice; sama kvadratnost nije dovoljna. U praktičnom rješavanju sistema često se koristi `np.linalg.solve`, a ne ručno računanje inverza.

### Pandas: tabela s nazivima kolona

`pd.DataFrame` pravi tabelu iz lista ili rječnika. `df['Make']` izdvaja kolonu, `df[['Make', 'MSRP']]` tabelu s dvije kolone. Za naziv s razmakom, poput `Engine HP`, koristi uglaste zagrade.

`iloc` bira po poziciji, a `loc` po oznaci indeksa ili logičkom uslovu. Nakon promjene indeksa na slova, `df.loc['b']` i `df.iloc[1]` mogu označavati isti red, ali koriste različite načine adresiranja.

```python
df.loc[df['Make'] == 'Nissan']
df.loc[df['Transmission Type'] == 'MANUAL']
df.groupby('Year')['MSRP'].mean()
```

Prva dva reda filtriraju automobile prema vrijednosti kolone. Treći dijeli automobile na grupe po godini i računa prosječnu cijenu svake grupe. U ovom notebooku `df` je mala demonstracijska tabela, ne cijeli skup svih automobila.

**Trebala si naučiti:** indeksiranje, vektorske operacije, oblike nizova, logičke maske, osnovni matrični račun i izbor/grupisanje podataka u tabeli.

**Vježba bez gledanja:** napravi tabelu pet studentica s godinom studija i bodovima. Izdvoji drugu godinu, izračunaj prosjek po godini i dodaj kolonu `polozila`.

## 2. Istraživanje i čišćenje stanova u Tuzli

Datoteka: [EDA_tuzla_stanovi.ipynb](aILab-ml1/EDA_tuzla_stanovi.ipynb).

EDA znači istraživačka analiza podataka. Ovdje još ne treniraš model: pokušavaš shvatiti kakvi su podaci i kojim vrijednostima možeš vjerovati.

1. `pd.read_csv` učitava oglase u tabelu.
2. `head`, `shape` i `info` pokazuju primjere, veličinu, tipove i popunjenost kolona.
3. `describe(include='all')` daje statistički pregled i za brojeve i za tekst.
4. `isna().sum()` broji nedostajuće vrijednosti po koloni.

### Zašto pišemo funkcije za čišćenje

`parse_cijena` treba od `85.000 KM`, `85 000` i sličnih zapisa dobiti broj. Funkcija prvo provjerava nedostaje li vrijednost, uklanja oznaku valute i razmake, zatim razlikuje završetak `.0` od separatora hiljada. `float` pretvara tekst u broj; `except ValueError` vraća `np.nan` za neprepoznat zapis.

Posebno je važno ne pretvoriti `98900.0` u `989000`: to bi deset puta povećalo cijenu. Pravila parsera zavise od očekivanog formata podataka; ova funkcija nije univerzalni parser valuta.

```python
df['cijena_km_clean'] = df['cijena_km'].apply(parse_cijena)
```

`apply` poziva funkciju za svaku vrijednost kolone. Funkciji se predaje pojedinačna vrijednost, a rezultat se sprema u novu kolonu. Sirova kolona ostaje dostupna za provjeru.

`parse_kvadratura` uklanja jedinice; `clean_naselje` uklanja dodatak grada i ujednačava slova; `parse_sprat` pretvara „prizemlje” u 0. `parse_godina` za raspon uzima sredinu: to je procjena, ne podatak o tačnoj godini izgradnje.

Kolona `stanje` miješa fizičko stanje i namještenost. Zato se razdvaja na dvije kolone. Za „Namješten” fizičko stanje ostaje nepoznato, umjesto da ga izmišljamo. Nedostajuća vrijednost nakon takvog razdvajanja može biti ispravan rezultat.

### Duplikati, ekstremi i grafovi

`duplicated` traži ponovljene redove bez ID-a oglasa. `between` pravi uslove za razumne opsege površine i cijene po m². `drop_duplicates` uklanja ponovljene zapise, a `.copy()` pravi zasebnu tabelu. Nepoznat sprat se u rješenju zadržava; nije isto što i dokazano pogrešan sprat.

- Histogram pokazuje raspodjelu jedne veličine.
- Boxplot poredi raspodjele između kategorija.
- Scatter prikazuje parove dvije brojevne veličine.
- `groupby` poredi grupe, ali prosjek naselja s dva oglasa nije jednako pouzdan kao prosjek naselja s mnogo oglasa.

Na priloženim podacima nakon čišćenja ostaje 636 od 668 redova. Spearmanova korelacija površine i cijene po m² je približno −0,07: to je **vrlo slaba povezanost**, pa ne treba zaključiti da sama veličina dobro objašnjava cijenu po m². Korelacija ne dokazuje uzročnost.

**Trebala si naučiti:** da najveći dio analize počinje razumijevanjem podataka, da čišćenje traži obrazložena pravila i da graf mora podržavati zaključak.

**Vježba:** dodaj namjerno pogrešne cijene i provjeri parser ručno. Zatim poredi prosjek i medijan po naselju uz broj oglasa.

## 3. Samostalna EDA: kućne mačke

Datoteka: [Zadaca_dio2_macke.ipynb](aILab-ml1/zadaca2/Zadaca_dio2_macke.ipynb).

Ovdje ponavljaš isti postupak na drugoj temi. Cilj je da znaš prenijeti proces, a ne zapamtiti nazive kolona o stanovima.

`pd.read_csv(URL)` čita podatke s interneta. Nedostajući `hunt` popunjava se za mačke koje ne donose plijen. To je pretpostavka ovog notebooka: **ne donositi plijen nije dokaz da mačka ne lovi**. Takvu odluku treba zabilježiti i razmotriti njen uticaj.

`replace` ujednačava kategorije sterilizacije i prevodi oznake spola. Sati provedeni u kući dobijaju čitljive oznake grupa. `duplicated` provjerava ID-eve. Histogram prikazuje starost, boxplot plijen po spolu, a barplot prosječan plijen po grupama vremena u kući.

Zaključak iz posmatranih podataka treba glasiti „više vremena u kući povezano je s manje donesenog plijena”. Slični prosjeci mužjaka i ženki ne dokazuju da spol nikada ne utiče; za takvu tvrdnju trebala bi dodatna analiza. Završni tekst originalnog notebooka koristi jače uzročne tvrdnje nego što sami grafovi opravdavaju.

**Trebala si naučiti:** samostalno postaviti pitanje, očistiti podatke, izabrati graf i napisati odmjeren zaključak.

**Vježba:** promijeni temu istraživanja na starost i plijen. Prije gledanja rezultata napiši hipotezu, pa provjeri podržava li je graf.

## 4. Predviđanje cijene stana: regresija

Datoteka: [radionica2.ipynb](alLab-ml2/radionica2.ipynb).

Ovdje prelaziš s opisa podataka na predviđanje. Cilj je broj: cijena stana u KM. To je **regresija**.

### Prvo jednostavno pravilo

`cijena = kvadratura × 4160` je početni model za poređenje, odnosno baseline. Koristi se prije složenijih metoda da znaš jesu li one uopće korisne.

MAE je prosječna apsolutna greška. RMSE kvadrira greške, računa njihov prosjek i korijen, pa jače kažnjava velike promašaje. Obje metrike su ovdje u KM; manje je bolje.

### Podjela i učenje

```python
y = df['cijena_km']
train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
X = df[['kvadratura_m2']]
model = LinearRegression()
model.fit(X.loc[train_idx], y[train_idx])
predikcije = model.predict(X.loc[test_idx])
```

1. `y` je ono što želiš predvidjeti, odnosno ciljna vrijednost.
2. Indeksi se dijele na 80% za učenje i 20% za provjeru. `random_state` čini podjelu ponovljivom.
3. `X` sadrži ulazne podatke. Duple zagrade zadržavaju oblik tabele.
4. Pravi se netreniran model linearne regresije.
5. `fit` iz podataka za učenje određuje težine i slobodni član.
6. `predict` koristi naučene parametre za stanove koje nije koristio u `fit`.

Naučena formula samo s površinom približno je `cijena ≈ 3689 × m² + 25427` na ovoj podjeli. Slobodni član ne treba tumačiti kao realnu cijenu stana od 0 m²: model nije potvrđen za takav primjer.

### Više ulaza i druga vrsta modela

`brojcane` dodaje sobe, sprat, godište i druge podatke. `pd.get_dummies` kategorije poput naselja pretvara u indikatorske kolone. Primjer: `naselje_Stupine = 1` ako je stan na Stupinama.

Random forest gradi više stabala i usrednjava njihova predviđanja. Može naučiti nelinearne odnose i kombinacije uslova bez unaprijed zadane formule.

Feature engineering znači kreiranje korisnih ulaza: starost zgrade, prizemlje, visok sprat bez lifta, hitan oglas i površina po sobi. Ulaz mora biti dostupan i kada predviđaš novi stan. Ne smiješ koristiti cijenu stana da iz nje praviš ulaz za predviđanje te iste cijene.

Domaća zadaća poredi modele sa i bez `m2_po_sobi`. Na ovoj podjeli ta kolona malo pogoršava rezultat: oko +3 KM RMSE za linearnu regresiju i +529 KM za random forest. Nova kolona nije automatski poboljšanje.

U notebooku se isti test skup koristi za više pokušaja. Za strogu procjenu napravi train/validation/test: biraj model na validaciji, a završni test koristi jednom. Kod za dummy kolone ovdje gleda ukupne kategorije; u ozbiljnijem postupku encoder uči samo na train skupu i obrađuje nepoznate kategorije preko pipelinea.

**Trebala si naučiti:** X/y, baseline, train/test, fit/predict, regresiju, MAE/RMSE, kodiranje kategorija i provjeru korisnosti novih osobina.

**Vježba:** ponovi postupak bez gledanja na drugom skupu s brojčanom ciljnom vrijednošću. Objasni zašto je tvoj model bolji ili lošiji od jednostavnog pravila.

## 5. Odlazak korisnika: klasifikacija i evaluacija

Datoteka: [radionica3_churn.ipynb](alLab-ml3/radionica3_churn.ipynb).

Cilj je da/ne: hoće li korisnik otići. To je **binarna klasifikacija**. `yes` se pretvara u 1, a `no` u 0. Prazni zapisi naplaćenog iznosa pretvaraju se u NaN i zatim popunjavaju nulom; takva odluka ima smisla samo uz kontekst podataka.

Podaci se dijele na train, validation i test. Kolona `churn` uklanja se iz ulaza: kada bi je model vidio, dobio bi odgovor umjesto problema koji treba naučiti.

`groupby(...).churn.mean()` računa udio odlazaka u grupi jer je prosjek nula i jedinica jednak udjelu jedinica. Mutual information procjenjuje povezanost kategorijske osobine i cilja, ali ne dokazuje uzrok niti samostalno određuje najbolji skup ulaza.

### Zašto fit_transform i transform nisu isto

```python
dv = DictVectorizer(sparse=False)
X_train = dv.fit_transform(train_dict)
X_val = dv.transform(val_dict)
```

`DictVectorizer` pretvara rječnike u numeričke ulaze. `fit_transform` prvo nauči skup izlaznih kolona na train podacima i zatim ih kodira. `transform` koristi već naučen raspored na validaciji. Ako zasebno radiš `fit` na validaciji, kolone ne moraju predstavljati iste stvari.

### Vjerovatnoća i odluka

Logistička regresija računa `z = w0 + w1*x1 + ...`, zatim sigmoidom `1/(1+exp(-z))` dobija vrijednost između 0 i 1. `predict_proba(... )[:, 1]` izdvaja procjenu za klasu odlaska. Ta procjena nije garancija i može biti loše kalibrisana.

`y_pred >= 0.5` donosi odluku pri pragu 0,5. Promjena praga ne trenira novi model: mijenja način korištenja njegovih procjena.

### Kako čitati greške

| Oznaka | Stvarno stanje | Odluka modela | Posljedica u priči |
| --- | --- | --- | --- |
| TP | Odlazi | Odlazi | Popust šaljemo rizičnom korisniku |
| FP | Ostaje | Odlazi | Nepotreban popust |
| FN | Odlazi | Ostaje | Propušten rizičan korisnik |
| TN | Ostaje | Ostaje | Ispravno ne šaljemo popust |

- Accuracy: `(TP + TN) / svi`.
- Precision: `TP / (TP + FP)` — koliko je među označenima zaista pozitivnih.
- Recall: `TP / (TP + FN)` — koliko smo stvarnih pozitivnih pronašli.
- F1: harmonijska sredina precisiona i recalla.

Niži prag uglavnom označava više korisnika, povećava recall i šalje više ponuda. Tačan precision ne mora se mijenjati uredno na svakom koraku u konačnom uzorku.

Trošak `(TP + FP) * cijena_popusta + FN * 100` bira prag prema poslovnoj cijeni, a ne prema najvećoj accuracy. To je pojednostavljena simulacija koja pretpostavlja korist popusta; sama predikcija odlaska ne dokazuje da će ponuda spriječiti odlazak.

K-fold više puta mijenja podjelu za učenje/provjeru i izvještava o prosjeku i rasipanju rezultata. Parametar `C` upravlja jačinom regularizacije logističke regresije: manje `C` znači jaču regularizaciju.

**Trebala si naučiti:** razliku procjene vjerovatnoće i odluke, matricu konfuzije, metrike, prag, cijenu grešaka, regularizaciju i cross-validation.

**Vježba:** ručno izračunaj metrike za TP=20, FP=5, FN=10, TN=65. Zatim objasni bi li birala više precisiona ili recalla za određeni poslovni cilj.

## 6. Kvarovi mašina: rijetka klasa i fizičke osobine

Datoteka: [radionica3_masine.ipynb](alLab-ml3/radionica3_masine.ipynb).

Postupak je sličan churnu, ali kvarova ima samo oko 3,4%. Zato model „nikad nema kvara” već ima accuracy oko 96,6%.

Temperature iz Kelvina pretvaraju se u Celzijuse oduzimanjem 273,15. `stratify` približno čuva udio kvarova u podskupovima. U ulaze idu senzori i tip mašine; oznake vrste kvara ne koristimo kao prediktore jer otkrivaju ishod.

Početna logistička regresija ima accuracy oko 97,1%, ali pronalazi samo 14 od 68 kvarova. Recall je oko 21%. Ovdje se jasno vidi zašto accuracy nije dovoljna.

Porede se logistička regresija, stablo, random forest, KNN i gradient boosting. KNN koristi `StandardScaler` u pipelineu jer računa udaljenosti: bez skaliranja osobina s velikim brojevima može dominirati računom.

Fizičke osobine:

```python
snaga_W = moment_Nm * brzina_okretaja_rpm * 2 * np.pi / 60
razlika_temp_C = temp_procesa_C - temp_zraka_C
habanje_x_moment = habanje_alata_min * moment_Nm
```

Prvi red pretvara broj obrtaja u ugaonu brzinu i množi je momentom. Drugi izdvaja razliku temperatura. Treći omogućava modelu da vidi zajednički efekat habanja i opterećenja. Poznavanje teme može biti jednako važno kao izbor algoritma.

**Trebala si naučiti:** neuravnotežene klase, poređenje s baselineom, izbor metrike, skaliranje i osobine izvedene iz domenskog znanja.

**Vježba:** objasni bez koda kako je moguće istovremeno imati accuracy 97% i loše otkrivati kvarove.

## 7. Slike odjeće i CNN

Datoteka: [radionica4_dio1_cnn.ipynb](alLab-ml4/radionica4_dio1_cnn.ipynb).

Slika je niz brojeva. Fashion-MNIST ima slike 28×28 piksela i deset kategorija odjeće. Oblik `(60000, 28, 28)` znači 60.000 takvih slika, a ne 60.000 piksela.

```python
X_train = (X_train / 255.0).astype('float32')[..., np.newaxis]
```

Dijeljenje pretvara intenzitete iz raspona 0–255 u 0–1. `float32` određuje tip brojeva. `np.newaxis` dodaje dimenziju kanala, pa oblik postaje `(60000, 28, 28, 1)`. `...` je ovdje valjana NumPy sintaksa, a ne nedovršen zadatak.

### Dense mreža

`Flatten` pretvara sliku u niz od 784 broja. `Dense(128, activation='relu')` pravi skriveni sloj; ReLU propušta pozitivne vrijednosti i postavlja negativne na nulu. `Dense(10, activation='softmax')` daje deset izlaznih vrijednosti koje se sabiraju na 1.

### Konvoluciona mreža

`Conv2D(32, 3)` uči 32 filtera veličine 3×3. Svaki filter koristi iste težine na različitim mjestima slike, pa mreža može prepoznavati lokalne obrasce. `MaxPooling2D(2)` smanjuje prostorne dimenzije uzimanjem maksimuma iz lokalnih prozora.

Drugi blok uči složenije obrasce. Nakon njega `Flatten` i Dense slojevi odlučuju o klasi. CNN čuva prostorne odnose tokom ranijih slojeva, dok Flatten na samom početku Dense mreže uklanja eksplicitnu organizaciju redova i kolona.

`compile` bira optimizator, funkciju gubitka i metrike. `fit` obavlja trening. Epoha je prolaz kroz skup za učenje; batch je grupa primjera za jedan korak ažuriranja. Loss upravlja učenjem, a accuracy prati udio tačnih klasifikacija.

Ako train accuracy raste dok validacijska stagnira ili pada, to može ukazivati na overfitting. Dropout tokom treninga nasumično isključuje dio aktivacija radi regularizacije. Matrica konfuzije i prikaz pogrešnih slika pokazuju šta model zapravo miješa. Velika softmax vrijednost ne garantuje tačnost.

**Trebala si naučiti:** oblik slike, normalizaciju, slojeve mreže, loss/optimizator, trening, overfitting i analizu grešaka.

**Vježba:** izračunaj oblike kroz CNN: 28→26→13→11→5. Objasni zašto prvi Conv2D ima `(3×3×1+1)×32 = 320` parametara.

## 8. Transfer learning

Datoteka: [radionica4_dio2_transfer_learning.ipynb](alLab-ml4/radionica4_dio2_transfer_learning.ipynb).

Fotografije su veće, u boji i raznovrsnije od Fashion-MNIST-a. Umjesto učenja svih filtera od nule, koristi se MobileNetV2 s težinama naučenim na ImageNetu.

`image_dataset_from_directory` čita foldere i njihove nazive pretvara u klase. Skup za test ima `shuffle=False` kako bi redoslijed slika ostao usklađen s oznakama prilikom prikaza matrice konfuzije.

```python
baza = mobilenet_v2.MobileNetV2(input_shape=VELICINA + (3,), include_top=False, weights='imagenet')
baza.trainable = False
```

Prvi red učitava istreniranu bazu bez originalnog izlaznog klasifikatora. `(3,)` označava tri kanala boje. Drugi red zamrzava težine baze: trening novog klasifikatora ih ne ažurira.

`Rescaling(1/127.5, offset=-1)` pretvara piksele u očekivani raspon približno −1 do 1. `baza(x, training=False)` koristi bazu u režimu inferencije, što je posebno važno za ponašanje BatchNormalization slojeva. GlobalAveragePooling sabija svaku mapu osobina u jedan prosjek, Dropout regularizuje, a novi Dense sloj predviđa deset klasa odjeće.

Ovo je korištenje zamrznute baze. **Fine-tuning** bi značio odmrzavanje dijela baze i dodatno pažljivo treniranje, obično s manjim learning rateom; taj korak se ovdje ne provodi.

Model uvijek bira među poznatim klasama. Ako mu daš šolju, i dalje može reći „majica”: nema ugrađenu jedanaestu klasu „nije odjeća”.

**Trebala si naučiti:** ponovno korištenje istrenirane mreže, zamrzavanje težina, prilagođavanje izlaza i odgovarajuću obradu ulaza.

**Vježba:** objasni razliku između `include_top=False`, `trainable=False` i `training=False`; svaki ima drugu ulogu.

## 9. LLM modeli i prompting

Datoteka: [R5_LLM_i_prompting.ipynb](alLab-ml5/R5_LLM_i_prompting.ipynb).

Ovdje ne treniraš novi jezički model. Python šalje zahtjeve već postojećem modelu preko API-ja.

`OpenAI()` pravi klijenta koji koristi API ključ iz okruženja. `client.responses.create` šalje zahtjev; `model` bira model, `instructions` određuje ponašanje, a `input` nosi pitanje ili historiju razgovora. `output_text` je tekst odgovora; `usage` sadrži podatke o potrošnji tokena.

Token je jedinica teksta koju model obrađuje, nije nužno cijela riječ. Cijena primjera računa se kao broj ulaznih i izlaznih tokena puta odgovarajuće cijene. Za 15 učesnica i 200 pitanja imamo 3.000 poziva. Brojevi cijena u notebooku su zadane vrijednosti vježbe, ne potvrđen aktuelni cjenovnik.

### Šta radi dobar prompt

Prompt za Studentskog asistenta određuje ime, dozvoljene teme, jezik i maksimalnu dužinu. Testira se i pitanje iz teme i pitanje izvan teme. Instrukcija nije programska garancija da će model uvijek poštovati pravila.

Zero-shot opisuje zadatak bez primjera. Few-shot dodaje primjere, npr. pitanje o biografiji → `CV`. Za korištenje rezultata u programu važno je dosljedno formatiranje, a ne samo smislen tekst.

Prompt za CV zadaje ulogu, kontekst, zadatak, format i ograničenja. Ne smije pretvoriti „bilo je ok tačno” u izmišljenu tvrdnju o 95% tačnosti. Uredan stil ne opravdava izmišljene rezultate.

### Strukturiran odgovor i historija

Pydantic klasa opisuje polja i tipove: `pozicija: str`, `tehnologije: list[str]`, `junior: bool`. `responses.parse(..., text_format=OglasZaPosao)` traži izlaz prema toj strukturi. Ispravna struktura ne garantuje istinitost vrijednosti; odbijanje ili nepotpun odgovor također treba obraditi u stvarnoj aplikaciji.

Historija je lista rječnika s `role` i `content`. Dodaje se poruka korisnika, šalje zahtjev i dodaje odgovor asistenta. `history[-6:]` šalje samo posljednjih šest poruka. To znači šest pojedinačnih poruka, ne šest parova pitanje–odgovor. Raniji podaci mogu ispasti iz konteksta.

`previous_response_id` povezuje pozive preko servera; nije isto što i ograničavanje historije i ne znači besplatno pamćenje.

**Trebala si naučiti:** API zahtjev/odgovor, tokene, instrukcije, few-shot, strukturiran izlaz, historiju i ograničenja pouzdanosti.

**Vježba:** napiši prompt za klasifikaciju pitanja, napravi deset ulaza s očekivanim kategorijama i provjeri rezultate umjesto oslanjanja na jedan uspješan primjer.

## 10. RAG: odgovaranje iz vlastitih dokumenata

Datoteke: [R6_RAG_i_baza_znanja.ipynb](alLab-ml6/R6_RAG_i_baza_znanja.ipynb), [rag.py](alLab-ml6/rag.py), [test_set.json](alLab-ml6/test_set.json).

RAG povezuje pretragu dokumenata i generisanje odgovora. Ne mijenja težine jezičkog modela. Umjesto toga, prije odgovora pronalazi relevantan tekst i šalje ga modelu kao kontekst.

### Koraci

1. **Učitavanje:** `.md` i `.txt` čitaju se kao tekst; za PDF se izvlači tekst sa stranica.
2. **Chunking:** veliki dokument dijeli se na manje dijelove. U notebooku je to po broju znakova s preklapanjem; u `rag.py` prvenstveno po pasusima i rečenicama.
3. **Embedding:** svaki dio dobija numerički vektor koji predstavlja neke osobine značenja.
4. **Normalizacija:** vektor se dijeli svojom dužinom.
5. **Pretraga:** pitanje se također pretvara u embedding, a zatim poredi s vektorima dijelova.
6. **Filtriranje:** zadržavaju se najbolje ocijenjeni dijelovi koji prolaze prag.
7. **Odgovor:** tekstovi i pitanje šalju se LLM-u uz zahtjev da koristi samo dati kontekst i navede izvore.
8. **Evaluacija:** provjeravaju se očekivani odgovori i odbijanje pitanja bez izvora.

```python
scores = chunk_vectors @ (q / norma)
indeksi = np.argsort(-scores)[:k]
```

Prvi red računa sličnost pitanja sa svim normalizovanim vektorima dokumenata. Drugi sortira indekse od najveće ocjene i uzima prvih `k`. Minus mijenja redoslijed sortiranja; ne mijenja značenje vektora.

Kosinusna sličnost je `a·b / (||a|| ||b||)`. Nije vjerovatnoća tačnog odgovora. Tekst može biti tematski sličan pitanju, a da ipak ne sadrži traženi datum ili ime.

Za chunking sa `size=600` i `overlap=100`, sljedeći dio počinje 500 znakova nakon prethodnog. Preklapanje čuva dio konteksta na granicama; veličine su u znakovima, ne u tokenima.

`rag_answer` traži četiri dijela, odbacuje ocjene ispod praga i formira kontekst `[izvor]\ntekst`. Ako nema prihvaćenih dijelova, notebook odmah vraća da informacija nije u bazi. Ako neki dijelovi prođu prag, model i dalje mora provjeriti sadrže li odgovor.

`rag.py` organizuje isti postupak u funkcije i klasu `Index`. `save`/`load` čuvaju i učitavaju lokalni indeks, a fingerprint otkriva promjenu dokumenata ili ključnih postavki. Tako se embeddings ne računaju ponovo pri svakom pitanju. U toj datoteci odgovor bez relevantnih izvora i dalje ide kroz LLM s oznakom da nema konteksta; ponašanje nije potpuno isto kao trenutno rješenje `rag_answer` u notebooku.

Test set ima deset pitanja, od kojih su najmanje dva namjerno bez odgovora u bazi. Provjeravaš odvojeno: je li pronađen dobar izvor, je li odgovor tačan, je li naveden pravi izvor i odbija li model nagađati.

**Trebala si naučiti:** embeddings, kosinusnu sličnost, chunking, top-k pretragu, prag, izgradnju konteksta, navođenje izvora i evaluaciju RAG-a.

**Vježba:** dodaj svoj dokument i napiši tri pitanja: jedno na koje dokument jasno odgovara, jedno koje je samo slične teme i jedno koje je potpuno izvan baze.

## Redoslijed samostalnog učenja

Ne počinji od memorisanja CNN slojeva ili promptova. Ako ne možeš objasniti listu, funkciju i izbor kolone, prvo uvježbaj temelje.

| Redoslijed | Teme | Znak da možeš dalje |
| --- | --- | --- |
| 1 | Python: varijable, brojevi, stringovi, liste, rječnici, indeksi, slicing, uslovi i petlje | Bez pomoći obradi listu rječnika i filtriraj zapise |
| 2 | Funkcije, argumenti, return, scope, mutabilnost, izuzeci, import, datoteke i putanje | Napiši i provjeri funkciju za pretvaranje neurednog teksta u broj |
| 3 | Jupyter, virtualna okruženja, paketi, Git i čitanje grešaka | Restart/Run All radi; znaš pregledati vlastite izmjene |
| 4 | NumPy: shape, dtype, maske, broadcasting, axis, dot/@ | Ručno i kodom objasni iste male račune |
| 5 | Pandas: Series/DataFrame, loc/iloc, tipovi, NaN, duplikati, apply, groupby, merge | Očisti novi CSV bez prepisivanja notebooka |
| 6 | Statistika i grafovi: prosjek/medijan, rasipanje, outlieri, korelacija, uzročnost, uzorak | Napiši tri zaključka koja grafovi zaista podržavaju |
| 7 | ML postupak: cilj/ulazi, baseline, train/validation/test, leakage, preprocessing | Napravi pošteno poređenje jednostavnog i složenijeg modela |
| 8 | Regresija: linearni model, reziduali, MAE/RMSE, stabla, random forest, osobine | Objasni grešku u izvornim jedinicama problema |
| 9 | Klasifikacija: sigmoid, prag, konfuzija, precision/recall/F1, neuravnotežene klase | Ručno izračunaj metrike i izaberi ih prema cijeni grešaka |
| 10 | Generalizacija: overfitting, regularizacija, skaliranje, pipeline, cross-validation | Odvoji izbor modela od završne procjene |
| 11 | Neuronske mreže: težine, aktivacije, loss, gradijent, backpropagation, Adam, batch/epoha | Objasni šta se ažurira tokom jednog koraka treninga |
| 12 | CNN i transfer learning: filteri, pooling, kanali, augmentacija, dropout, zamrzavanje | Nacrtaj oblike kroz mrežu i objasni koje se težine treniraju |
| 13 | API/LLM: HTTP osnove, JSON, ključevi, tokeni, promptovi, Pydantic, historija | Napravi mali klijent i testiraj izlaz na više primjera |
| 14 | RAG: chunking, embeddings, vektori, retrieval, kontekst, izvori, evaluacija | Napravi malu bazu i pokaži gdje pouzdano zna, a gdje treba odbiti |

Za matematiku prvo ponovi razlomke, funkcije, srednje vrijednosti i osnovnu vjerovatnoću. Zatim vektore, matrice i skalarni proizvod; prije dubljeg učenja dodaj intuiciju izvoda i gradijenta. Ne moraš prvo savladati cijeli matematički kurs da bi radila prvu EDA analizu.

## Kako vježbati da ostane znanje

Za svaki korak: pročitaj mali dio, zatvori rješenje, napiši vlastiti primjer, pokreni ga i objasni rezultat naglas. Zatim promijeni jedan uslov i predvidi šta će se desiti prije izvršavanja. Vodi bilješke o greškama koje razumiješ, ne samo o ispravnom kodu.

Završni samostalni projekat: odaberi jedan CSV, očisti ga, napravi tri grafa, odvoji podatke, postavi baseline, istreniraj dva modela i objasni rezultate. Drugi mini-projekat: pet dokumenata, RAG pretraga i deset testnih pitanja. Ako to možeš napraviti i odbraniti bez prepisivanja, usvojila si glavne ciljeve ovih radionica.
