# Who Gets Bumped? Airline Overbooking and Fairness

My M.S. in Data Science capstone (DTSC 690, Eastern University, October 2026).

Airlines sell more tickets than they have seats because some passengers won't show up. That part is just good math. The harder question is what happens at the gate when too many people *do* show up: who loses their seat, and is that fair?

The project has two parts:

1. **A no-show model.** It predicts each passenger's chance of not showing up, and that prediction sets how many tickets to sell per flight.
2. **A fairness audit of the gate.** It compares a typical airline priority rule with a random lottery to see who ends up bumped.

All data is synthetic. Each simulated passenger has an income group the model never sees, so I can check whether "neutral" features end up acting as stand-ins for income.

## How it works

- **Bookings:** 200,000 simulated bookings with fare class (Basic, Main, Flexible, Business), loyalty status, days booked ahead, connecting flight, and group size. Fare class and loyalty status are correlated with the hidden income group, as they are in real life.
- **No-show model:** gradient boosting vs. logistic regression, trained on 70% of bookings and tested on 30%.
- **Booking limit:** for each 150-seat flight, keep selling until expected show-ups reach 101% of capacity.
- **At the gate:** volunteers go first (about 60% of the oversale). The rest are bumped involuntarily by one of two rules:
  - **Priority rule:** lowest fare first, then no loyalty status, then late check-in. These are factors U.S. DOT allows airlines to use.
  - **Lottery:** random among everyone who showed up.

## Results

**The model.** Gradient boosting reached a test AUC of 0.68, and logistic regression 0.67. The no-show rate was 9.8%. Fare class matters far more than any other feature:

```mermaid
xychart-beta horizontal
    title "Feature importance: AUC drop when the feature is shuffled"
    x-axis ["Fare class", "Days booked ahead", "Group size", "Connecting flight", "Loyalty status"]
    y-axis "AUC drop" 0 --> 0.12
    bar [0.109, 0.026, 0.021, 0.017, 0.007]
```

Flexible and Business passengers are the most likely no-shows: 14.4% and 20.6% average predicted no-show, versus about 7% for Basic and Main. They are the reason airlines overbook in the first place.

**The gate.** Across 1,187 simulated flights (766 oversold), 1,920 passengers volunteered and 1,243 were bumped involuntarily. With the same flights and the same number of bumps, only the selection rule changes:

| Income group (hidden) | Bumps per 10,000 boarded: priority rule | Bumps per 10,000 boarded: lottery |
|---|---|---|
| Low | **136.0** | 70.4 |
| Middle | 43.6 | 67.2 |
| High | **10.5** | 69.3 |

```mermaid
xychart-beta
    title "Involuntary bumps per 10,000 passengers: priority rule (bars) vs lottery (line)"
    x-axis ["Low income", "Middle income", "High income"]
    y-axis "Bumps per 10,000" 0 --> 150
    bar [136.0, 43.6, 10.5]
    line [70.4, 67.2, 69.3]
```

- Under the priority rule, low-income passengers are bumped **13 times as often** as high-income passengers. Under the lottery, the ratio is about 1.
- Income was never an input. Fare class and loyalty status carried it.
- Every involuntary bump under the priority rule landed on a Basic-fare passenger. The rule protects the high-fare passengers who are most likely to no-show, which is what drives overbooking in the first place.

The absolute rates are stylized because the data is synthetic. The point is the ratio and the mechanism.

## What I recommended

1. **Volunteers first, always.** No involuntary bump while the offer can still go up.
2. **Audit the priority rules for disparate impact**, the same way you would audit any model output.
3. **Disclose the criteria at booking**, in plain language.
4. **Notify early.** Use the forecast to ask for volunteers before passengers get to the airport. Research shows this costs a fraction of what gate offers do.
5. **Set a compensation floor** that doesn't shrink with the fare paid.

## Run it

```bash
pip install -r requirements.txt
python overbooking_simulation.py    # about 15 seconds; writes tables to results/
```

## Limitations

- Synthetic data. Real no-show models use much richer booking and itinerary data, and would likely score a higher AUC.
- The gate model is simplified: one cabin, a fixed volunteer rate, and no rebooking or compensation dynamics.
- The income correlations are assumptions chosen to be plausible, not estimates from real airline data.

## Key references

- Lawrence, Hong & Cherrier (2003). *Passenger-based predictive modeling of airline no-show rates.* KDD.
- Barocas, Hardt & Narayanan (2023). *Fairness and Machine Learning.* MIT Press.
- Nazifi et al. (2021). *Proactive handling of flight overbooking.* Journal of Service Research.
- U.S. DOT, *Bumping & Oversales*; GAO-20-191, *Airline Consumer Protections* (2019).

*Taha Su · [LinkedIn](https://www.linkedin.com/in/tahasu)*
