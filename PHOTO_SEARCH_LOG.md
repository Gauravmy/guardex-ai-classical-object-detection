# Search for a real photograph with 4–5 apples and 4–5 oranges

The assignment asks for one photograph with 4–5 apples and 4–5 oranges (or similar). Only openly licensed,
real photographs were acceptable. Nothing was synthesised and presented as real.

## Round 1 (initial search): about 150 candidates

Sources: Wikimedia Commons (API + category browsing), Pexels and Unsplash. Result: Pexels photo 36737347 by Tony
Zohari (Pexels License), with **3 apples + 2 tangerines**. It was the best licence-clear real photo with
countable, separated, partly touching fruits on a plate/table.

## Round 2 (focused second attempt, December 2026): about 185 more results reviewed

| source | queries | reviewed | why nothing qualified |
|---|---|---|---|
| Pexels | "apples and oranges", "apples oranges flat lay" | ~45 | market stalls/piles (fruit not countable), baskets or bowls filling the frame, cut fruit, or fewer than 4 of each (e.g. 4 mandarins + 2 apples next to strawberries and a notepad) |
| Unsplash | "apples and oranges on table" | 20 (Unsplash+ excluded) | piles of hundreds of fruits, bowls, ≤ 3 oranges |
| Wikimedia Commons | "apples oranges table" | ~40 | paintings, cut fruit, mixed breakfast tables; the best (apples + lemons around a scale) has no oranges |
| Pixabay | "apples and oranges" | ~40 | baskets, market displays, cut fruit, single-fruit cut-outs |
| Openverse (Flickr CC etc.) | "apples and oranges on table", "apples oranges" (photographs) | ~40 | still lifes with 1–3 fruits, unrelated hits |

## Round 3 (final attempt with queries not used before, December 2026): 24 results, 8 inspected closely

Pexels query "mandarins and apples". The closest was photo 32369842 (3 apples + 3 oranges + bananas, one orange cut
off by the frame edge). The others were a glass jar or bowl with fruit inside (5945875, 5945878, 5945899), a market
display (21086377), 1 apple + 2 mandarins (6331123), 3 apples + mandarins under mint (35822740), or a cut
grapefruit on a mat (7782949). **None has 4–5 apples and 4–5 oranges as separate, countable fruits.** Searching
was stopped here on purpose, so the same sources are not queried again.

## Conclusion

No suitable openly licensed real photograph with ≥ 4 apples **and** ≥ 4 oranges as separate, countable fruits
was found in this time. The 3-apple + 2-tangerine Pexels photo is kept as the real input. This is a
**documented deviation** from the requested fruit count. The 4–5 + 4–5 configuration is covered only by
the clearly marked SYNTHETIC images, which are not photographs. The simplest full fix: the candidate takes
one photo of 4–5 apples + 4–5 oranges on a plain table and runs `python src/detect.py --image input/<photo>.jpg`.
