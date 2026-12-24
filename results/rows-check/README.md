# Rows and gaps checked on 15 random test photos (2026-12-10)

An AI model went through every row and every kept gap on 15 random SKU-110K test photos, with the rule
on the hand-drawn boxes, in three rounds of fixing and checking. The table is the last round. The check
sheets are not in the repository, to keep the number of dataset photos in it small.

| | Kept gaps | Empty | Marginal (narrow) | False |
|---|---|---|---|---|
| All 15 photos | 55 | 35 | 5 | 15 |
| The 12 photos seen roughly square-on, open shelves | 46 | 35 | 5 | 6 |

- The 6 false ones on the 12 photos: 4 products the labelers skipped, 1 sign, 1 short stack.
- The other 9 come from three views the rule does not support: fridge doors (test_2323, 7 door frames),
  a peg-hook wall (test_75) and a view down the aisle (test_1943).
- Still open: empty pusher slots rejected as busy (test_653), shelves that converge in the photo
  (test_192), and one shelf split into two interleaved rows (test_1576).

The first version of the rule took a bottle on the shelf above as stacked on the bottle below and
chained five shelves of test_728 into one row. Later changes to the rows came from the demo clip.
