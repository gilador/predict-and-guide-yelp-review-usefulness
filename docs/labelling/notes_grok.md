# Annotator B (Grok) notes — aspect labels

**File:** `labels_grok.json` · **n=100** · all positions 0–99 filled · values int 0/1 only.

**Prevalence (my labels):** food 76 · service 60 · price 31 · logistics 23 · ambience 34.  
**aspect_count:** 0→1 · 1→25 · 2→34 · 3→30 · 4→9 · 5→1. Only pos 35 is all-zero (content-free “give them a chance” blurb).

## Rule applications I held fixed

- **Mention ≠ sentiment.** Rudeness, cold food, scams still set the aspect to 1.
- **Wait for food = service** (speed); **queue/line to get in = logistics**.
- **Payment amount / fees / overcharge = price**; **payment method / card / collections process** → price if $ amount, service if staff behaviour; **cash-only style** would be logistics (none clear here).
- **Venue name alone ≠ food** unless something is eaten/drunk/tasted.
- **Non-restaurants** (movers, vet, hospital billing, U-Haul, postal, pool company, boxing gym, apt, thrift, ice rink): food=0 unless they actually mention eating/drinking (pos 86 truck stop food =1).
- **Cleanliness** coded as **ambience** (roach, bathrooms, spa scum, froyo dispensers), not service.

## Genuinely ambiguous (flag for human adjudication)

| pos | idx | Issue |
|----:|----:|-------|
| 1 | 38994 | **Movers packing quality** — broken glass, dirty blankets, wasteful boxes. Not food; people→service; $ overage→price. Is packing/operations **logistics**? I left logistics=0 (rules list parking/queues/hours/delivery/payment method, not “how they packed”). Could argue logistics=1 for move process. |
| 3 | 11021 | “they do a great job with everything” — vague overall praise. I set **service=0** (no people/speed detail), food=1 only. |
| 9 | 20866 | Dish names only, no commentary. Counted as **food=1** (mentions what to eat). Strict reading could argue 0 if “mentions” requires a predicate. |
| 12 | 26711 | Pre-dinner: greeted, clean, staff helped pick. **food=0** (not yet eaten). ambience=1 for clean/well-kept. |
| 20 | 7403 | “Liked better in smaller space” — coded **ambience=1**. Could be pure nostalgia, not space quality. |
| 27 | 13929 | Furniture shop: quality + price + “pleasurable experience.” Product quality has no aspect; I used **service=1** for ongoing staff experience. Thin. |
| 35 | 22639 | **All zeros** — no concrete food/staff/price/ops/space content. Intentional. |
| 42 | 32322 | Kids party: reimbursed no-show face painter → **price=1** (paid fee returned). Service for unengaging host. No food/logistics/ambience. |
| 47 | 807 | Symphony: restored hall + ticket value. Performance skill ≠ our aspects. **ambience=1, price=1**, service=0. |
| 48 | 36804 | Club: “trashy,” crowd, music, open late. **ambience=1, logistics=1** (hours). No service people named. |
| 54 | 23171 | “Everything wonderful and cheap… packed” — no dish named; still **food=1** (implies eating). crowd→ambience. |
| 57 | 28798 | Hospital **billing/collections**, not clinical care. service=1 (harassment/denial of help), price=1. No medical-procedure aspect in schema. |
| 59 | 21778 | “nondescript strip mall” → **logistics=1** (location). Borderline vs ambience. |
| 60 | 33556 | Private back room for rehearsal dinner → **ambience=1** (space). Not logistics (no parking/queue/hours). |
| 74 | 31110 | Repair shop: “2 weeks of waiting” vs Samsung → **logistics=1** (wait/timeline). Alternative: pure service fail, logistics=0. |
| 84 | 19045 | “Extremely slow for take out” — no food quality words. **service=1 only** (speed). food=0. |
| 89 | 33058 | Ice rink lodge: “menu looked good” but **did not order food** → food=0. Drinks $7 + skate rental $10 + insurance deal → price; line/sessions → logistics; lodge/firepit → ambience. |
| 98 | 5934 | Retail knick-knacks, “felt right at home.” **ambience=1 only.** No staff/price. Very thin product review for our schema. |

## Not ambiguous but easy to miss

- **pos 0** (optician): insurance savings is **price**, staff/doctor is **service**, glasses product is neither food nor ambience.
- **pos 28**: 30 min for beignets = **service** (food wait), not logistics.
- **pos 44**: hour line at Hattie B’s = **logistics** (queue), not service.
- **pos 78**: filthy bathrooms = **ambience**; hidden gratuity = **price** + **service**.
- **pos 87**: murky pool/spa scum = **ambience**; “for the price” = **price**; 9am housekeeping vs noon checkout request = **service** + **logistics**.

Independence: did not read any Annotator A file or labels.
