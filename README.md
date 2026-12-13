# Phot

Aparat na iPhone'a, który symuluje jasne obiektywy stałoogniskowe:
**35 mm f/1.4, 50 mm f/1.2, 85 mm f/1.2 i 135 mm f/1.8** – z podglądem efektu na żywo.

## Co robi aplikacja

- **Kąt widzenia** – przycina kadr do ekwiwalentu wybranej ogniskowej pełnej klatki.
- **Płytka głębia ostrości** – mapa głębi z sieci neuronowej (Depth Anything V2, Core ML)
  albo z wykrycia sylwetki (tryb *Osoba*). Rozmycie liczone z modelu cienkiej soczewki
  dla wybranej ogniskowej i przysłony.
- **Charakter szkła** – kształt bokeh z „kocimi oczami” na brzegach kadru, jasne krążki
  świateł, winietowanie, lekka aberracja chromatyczna i poświata przy pełnym otworze.
- **Kolor Phot** – ciepła, łagodna kolorystyka z ochroną odcieni skóry (można wyłączyć).
- Zdjęcia trafiają do aplikacji **Zdjęcia** jako HEIC z opisem obiektywu w EXIF.

Obsługa: stuknij w kadr, żeby ustawić ostrość. **AF** wraca do automatu.
Przycisk **Scena/Osoba** przełącza źródło głębi, a suwak zmienia przysłonę.

## Instalacja z Linux Mint na iPhone (bez Maca)

Pełna instrukcja krok po kroku jest w wiadomości od Claude'a. W skrócie:

1. Wyślij ten folder na GitHuba (`gh repo create phot --public --source=. --push`).
2. GitHub Actions sam zbuduje `Phot.ipa` na Macu w chmurze (zakładka **Actions**).
3. Pobierz `Phot.ipa` (`gh run download -n Phot-ipa`).
4. Zainstaluj na telefonie przez **Impactor**
   (`flatpak install flathub dev.khcrysalis.PlumeImpactor`) z darmowym Apple ID.
5. Na iPhonie włącz *Tryb dewelopera* i zaufaj certyfikatowi.

Z darmowym Apple ID aplikacja działa 7 dni. Potem powtórz krok 4.

## Struktura

```
Phot/App         – punkt wejścia SwiftUI
Phot/Camera      – AVFoundation: podgląd, zoom, ostrość, zdjęcia
Phot/Depth       – estymacja głębi (Core ML / Vision)
Phot/Render      – Metal: przygotowanie, bokeh, kompozycja + kolor
Phot/Model       – stan aplikacji, profile obiektywów, zapis zdjęć
Phot/Views       – interfejs
project.yml      – definicja projektu (XcodeGen)
scripts/         – pobieranie modelu głębi
.github/workflows/build.yml – automatyczne budowanie IPA
```

Model głębi: Depth Anything V2 Small w konwersji Apple do Core ML
(huggingface.co/apple/coreml-depth-anything-v2-small). Jest pobierany podczas budowania.
