# Aspect annotation protocol

Source text for the notebook cell disclosing the pre-labelling work. Both annotators
received exactly this; nothing below was added afterwards.

## Sample

100 reviews drawn from the TRAIN split of the 40,000-review sample
(`df[df.split=="train"].sample(100, random_state=42)`). Reproduced locally from the raw
Yelp dump and verified against the Colab session by fingerprint — `LAB_FP f291bcc27d4e`
matches, so these are bit-for-bit the reviews the notebook calibrates on.

The sample is **not** all restaurants: it contains opticians, movers, salons, hotels and
mechanics. For a moving company `food = 0` is correct, not a gap.

## The five aspects

Mark what the review **mentions**, not whether it is positive. *"Service was appalling"*
and *"service was lovely"* are both `service = 1`. This is topic labelling, not sentiment.

| Aspect | Counts as a mention |
| :--- | :--- |
| `food` | anything eaten or drunk — dish, ingredient, taste, portion, menu, coffee, drinks |
| `service` | the people — attentiveness, friendliness, rudeness, speed of service, staff knowledge |
| `price` | money — what it cost, the bill, value for money, cheap/overpriced, fees |
| `logistics` | practical facts — parking, waiting, queues, hours, reservations, location, delivery, payment method |
| `ambience` | the space — atmosphere, noise, decor, seating, lighting, cleanliness, crowding |

## Disambiguation rules

Fixed in advance so two annotators converge rather than drift:

- Payment **method** (cash only, card declined) is `logistics`. Payment **amount** is `price`.
- *"$12 for parking"* is **both** `price` and `logistics`.
- *"the fries were cold"* is `food`, not `service`.
- Naming a venue alone is not `food` — the review must say something about what was
  eaten or drunk.
- Waiting **for food to arrive** is `service` (speed of service). Waiting **in a queue to
  get in** is `logistics`.
- A review may carry 0, 1 or all 5 aspects. No minimum, no maximum.

## Procedure

1. **Annotator A** (Claude Opus 5) and **Annotator B** (Grok 4.5) label all 100
   independently. Neither sees the other's output; independence is what makes the
   agreement statistic mean anything.
2. Each also records the reviews it found genuinely ambiguous.
3. Inter-annotator agreement is computed per aspect (Cohen's kappa).
4. Disagreements are cross-checked against the LDA/NMF topic loadings **where the topics
   can speak to them**. The topic probe found the corpus organises by business type and
   sentiment rather than aspect, with only three of ten topics aspect-like — so this check
   supports `price`, `food` and `service` and says little about `logistics` and
   `ambience`.
5. A human adjudicates every remaining disagreement. Those adjudications are final.

## Honest limitations, to state in the notebook

- Both annotators are large language models. They are **not independent the way two humans
  are** — they may share blind spots, so the reported kappa overstates reliability relative
  to human–human agreement.
- The five aspects were chosen a priori from the HEx2 spec (`service` and `price` are named
  there) plus domain intuition (`food`, `logistics`, `ambience`). They were **not derived
  from the corpus**. The topic probe justifies using an anchored layer but does not
  validate this particular taxonomy.
- Labelling happens **outside the notebook**. The label file and this protocol are
  committed as artifacts so the step is reproducible rather than hidden.
