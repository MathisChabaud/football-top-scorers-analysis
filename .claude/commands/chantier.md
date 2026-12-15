---
description: Démarre un chantier de la refonte
argument-hint: "[A0 | A1 | ... | D]"
---

Chantier à traiter : $ARGUMENTS

## Ce que tu lis d'abord, et rien de plus

1. La section de ce chantier dans `docs/revue/04-plan-de-refonte.md`, plus son
   § 0.3 (procédures de vérification) et son § 4.2 (règles des commits C).
2. La section « État courant » de `docs/revue/journal.md`. L'historique en
   dessous, seulement si l'état courant t'y renvoie. Si la dernière entrée de
   l'historique porte `commit : à compléter`, remplace-le par le hash que
   donne `git log`.
3. Dans `02-revue-ingenierie.md` et `03-revue-methodologique.md`, uniquement
   les constats dont l'identifiant figure dans ce chantier. Pas les synthèses,
   pas les annexes.
4. Les fichiers du dépôt que le chantier désigne.

Les numéros de ligne cités dans les revues datent du commit `edcef11` et ont
bougé. Retrouve le code par son contenu, jamais par sa ligne.

## Avant de modifier quoi que ce soit

Commence par la mesure « avant » prévue par la vérification du chantier, et
donne-moi ses résultats. Si elle ne correspond pas à ce que le plan annonce,
arrête-toi et explique : une référence fausse invalide tout ce qui suit.

Puis propose-moi ton plan d'exécution, commit par commit, et attends ma
validation.

## Pendant

- Tu ne traites que les constats listés pour ce chantier. Tout autre problème
  repéré va en une ligne sous « Hors périmètre, ouverts », dans l'état courant
  de `docs/revue/journal.md`, et tu continues.
- Tu n'indexes rien et tu ne commites rien. `git mv` est la seule exception.
- Tu ne lances aucune commande qui écrit dans `data/raw/` ni dans les trois
  dictionnaires non régénérables.
- Si tu dois écrire dans `data/processed/` ou `results/`, mon accord est déjà
  donné pour toute la refonte, mais dis-moi ce que tu écrases avant.

## À la fin

1. Lance toutes les vérifications du chantier et donne-moi leurs sorties
   brutes, pas un résumé. Si l'une échoue, ne la contourne pas : explique.
2. Écris le message de commit proposé dans `tmp/commit-msg.txt`, en anglais,
   au format du § 4.2 pour un commit C. Un fichier par commit si le chantier
   en compte plusieurs : `tmp/commit-msg-1.txt`, `tmp/commit-msg-2.txt`.
3. Mets à jour `docs/revue/journal.md` :
   - réécris l'état courant, en 30 lignes au plus : prochain chantier,
     références en vigueur, outillage, points hors périmètre encore ouverts.
     Retire ce qui ne sert plus ; un point hors périmètre traité en sort ;
   - ajoute à la fin de l'historique une entrée de 8 lignes au plus : titre
     `### <chantier> — <nom> · <date> · commit : à compléter`, constats
     couverts, une ligne pour les vérifications (résultat seul), ce qui a
     surpris. Les sorties brutes restent dans le chat et dans `tmp/refonte/`.
4. Dis-moi en trois lignes ce qui reste à faire de ma part.