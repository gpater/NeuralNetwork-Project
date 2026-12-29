# Υπολογιστική Νοημοσύνη — Εργαστηριακές ασκήσεις 2026-27

Υλοποιήσεις των εργαστηριακών ασκήσεων του μαθήματος Υπολογιστική Νοημοσύνη (ακ. έτος 2026-27), σε Java. Η εκφώνηση των ασκήσεων βρίσκεται στο αρχείο `YN_project_2026-27.pdf`.

## Δομή του repository

```
.
├── YN_project_2026-27.pdf      Εκφώνηση των εργαστηριακών ασκήσεων
├── Ask1/                       Άσκηση 1: ταξινόμηση τεσσάρων κατηγοριών με πολυεπίπεδο perceptron (MLP)
│   ├── PT1.java                MLP με 1 κρυμμένο επίπεδο
│   ├── PT2.java                MLP με 2 κρυμμένα επίπεδα
│   ├── PT3.java                MLP με 3 κρυμμένα επίπεδα (tanh· γράφει best_test_results.csv)
│   ├── classification_8000.txt Δεδομένα: 8000 παραδείγματα (x1 x2 κατηγορία)
│   ├── best_test_results.csv   Αποτελέσματα ελέγχου για το καλύτερο δίκτυο (x1, x2, correct)
│   ├── plot_errors.py          Σχεδιάζει τα σωστά (+) και λάθος (-) παραδείγματα του συνόλου ελέγχου
│   ├── best_model_plot.png     Η γραφική παράσταση που παράγει το plot_errors.py
│   └── report_ask1.pdf         Αναφορά της άσκησης
└── Ask2/                       Άσκηση 2: ομαδοποίηση με τον αλγόριθμο k-means
    ├── ClusterExercise.java    Υλοποίηση k-means, σφάλματος ομαδοποίησης και silhouette
    ├── ClusterExercise.class   Μεταγλωττισμένη έκδοση της ClusterExercise
    ├── clustering_1100.txt     Δεδομένα: 1100 σημεία στο επίπεδο (x y)
    ├── graphDraw.py            Σχεδιάζει τα σημεία και τα κέντρα από το αρχείο results.txt
    └── report_Ask2.pdf         Αναφορά της άσκησης
```

## Απαιτήσεις

- Java JDK 8 ή νεότερο (`javac`, `java`)
- Python 3 με `matplotlib` (για τα διαγράμματα) και `pandas` (μόνο για το `plot_errors.py` της Άσκησης 1)

## Άσκηση 1 — Πολυεπίπεδο perceptron (MLP)

Τα προγράμματα `PT1`, `PT2`, `PT3` αντιστοιχούν σε δίκτυα με ένα, δύο και τρία κρυμμένα επίπεδα. Διαβάζουν το `classification_8000.txt`, χρησιμοποιούν τα πρώτα 4000 παραδείγματα για εκπαίδευση και τα υπόλοιπα 4000 για έλεγχο, και εκπαιδεύονται με gradient descent σε mini-batches. Οι σταθερές (διαστάσεις, αριθμός νευρώνων ανά επίπεδο) ορίζονται στην αρχή κάθε αρχείου.

```bash
cd Ask1
javac PT1.java PT2.java PT3.java
java PT1
java PT2
java PT3      # γράφει το best_test_results.csv
python3 plot_errors.py   # δημιουργεί το best_model_plot.png
```

Το `plot_errors.py` διαβάζει το `best_test_results.csv`, οπότε πρέπει να εκτελείται μετά το `PT3`.

## Άσκηση 2 — Ομαδοποίηση με k-means

Το `ClusterExercise.java` φορτώνει το `clustering_1100.txt`, εκτελεί k-means με `M` κέντρα (η σταθερά `M` ορίζεται στην αρχή του αρχείου, προεπιλογή 9), επιλέγει τα αρχικά κέντρα τυχαία από τα δεδομένα, υπολογίζει το σφάλμα ομαδοποίησης και αποθηκεύει τα κέντρα. Το `graphDraw.py` διαβάζει το αρχείο εξόδου `results.txt`, οπότε πρέπει να εκτελείται μετά το πρόγραμμα της Java.

```bash
cd Ask2
javac ClusterExercise.java
java ClusterExercise          # γράφει το results.txt
python3 graphDraw.py          # δημιουργεί το clusters_M9.png
```

## Αναφορές

Τα αποτελέσματα, τα διαγράμματα και τα συμπεράσματα κάθε άσκησης βρίσκονται στα αρχεία `report_ask1.pdf` και `report_Ask2.pdf`.
