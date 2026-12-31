# Why it is built this way

| Choice | Instead of | Why | What it costs |
|---|---|---|---|
| Compare with a random "no email" group | Compare before and after | Sales change for many reasons. A random group that got nothing shows what would have happened anyway | Some customers are left out on purpose |
| Check the split first | Go straight to the result | If the groups are not the size they should be, something broke, and no later number can be trusted | One extra step |
| Welch interval | Student's t-test, or picking a test after looking at the data | It stays correct when the groups vary by different amounts, and the choice is made before seeing results | Very slightly wider ranges |
| Show the range, not only the p-value | "Significant" or "not significant" | A manager needs to know how big the change is, and how big it could be | One more thing to explain |
| Holm adjustment for six comparisons | No adjustment, or Bonferroni | Testing more things gives luck more chances. Holm protects as well as Bonferroni and misses less | Harder to explain |
| Write out the planning formulas and check them against statsmodels | Only call the library | Every step can be explained, and the tests catch mistakes | More code to look after |
| Difference in differences and matching kept separate | One "causal" button | Each needs a different assumption. The user should have to say which one they believe | More to learn |

## When I would not trust the non-random methods

Difference in differences fails if the two groups were already drifting apart before the campaign. Matching fails if something
nobody measured decided who got the campaign. In both cases the honest answer is to run a proper test.
