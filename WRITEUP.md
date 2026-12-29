# FurFund: put sponsors in front of the pets who wait longest

_Draft. Fill every [bracket] from your notebook run and testing. Limit: 1,500 words._

## Problem
A bare "Donate Now" button gives people no particular animal or reason. Rescuers have little time or money for tools.

## What it does
A rescuer enters a pet's details and gets a sponsorship page: an estimate of how likely the pet is to wait 100+ days, profile improvements, and three suggested gifts based on the stated care cost.

## Who pays and how money arrives
Members of the public sponsor a named animal's monthly care. In a real deployment a payment provider would pay the verified rescuer or shelter directly. **Payments are simulated in this demo**; sponsor verification and payouts are not built.

## Model and validation
Logistic regression on 17 form fields from PetFinder.my Adoption Prediction ([n] pets). Target: not adopted within 100 days. Five folds grouped by rescuer.

| Model | AUC | Brier |
|---|---|---|
| Base rate | [ ] | [ ] |
| Logistic (shipped) | [ ] | [ ] |
| Gradient boosting | [ ] | [ ] |

In the top fifth of scores, [ ]% were still waiting, against [ ]% overall. Dogs AUC [ ], cats AUC [ ].

## Cost and margin
Static files, inference in the browser, no paid APIs. Expected hosting on a free static tier: about $0 per month per 1,000 users [confirm the host's limits]. Payment processing fees would still apply to real gifts.

Illustration only, not measured: per 1,000 monthly users, if 1% give RM20, that is RM200 before fees.

## Safeguards needed before real money
Verify rescuers, review pages before publishing, cap and rate-limit gifts, use the provider's fraud checks, and report how funds were spent. None of these are built.

## Limitations
- Trained on adoption speed, not donations. It cannot say how much a page will raise.
- Whether featuring slow-to-adopt pets raises more money is untested.
- Profile tips are associations, not proven causes.
- The data is from one platform and period.
- The cover photo is displayed, not analysed.
