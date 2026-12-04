# rq3_importance: which coded fields matter most

- XGBoost on the 249 coded fields, tuned per event on validation (same as RQ1).
- Each field, question (subgroup) or group is shuffled 5 times in the test set; the table shows how much test AP drops on average. Bigger = more important.
- Groups are shuffled as a whole, so a group's drop can be larger than the sum of its fields (fields in a group can stand in for each other).

## AP drop by group (average over the six events)

| Name | Fields | AP drop |
|---|---|---|
| Operations | 101 | 0.267 |
| Human factors | 12 | 0.153 |
| Personnel | 102 | 0.098 |
| Environment | 34 | 0.007 |

## AP drop by group, per event

| Event | Environment | Human factors | Operations | Personnel |
|---|---|---|---|---|
| Station Ops | 0.002 | 0.003 | 0.496 | 0.092 |
| Speed - MAS | -0.002 | 0.043 | 0.237 | 0.100 |
| Emerg/Penalty Brake | 0.028 | 0.008 | 0.286 | 0.122 |
| Mechanical (less) | 0.010 | 0.415 | 0.099 | 0.052 |
| Signal - OBCS | -0.001 | 0.386 | 0.153 | 0.104 |
| Speed - TSR | 0.004 | 0.064 | 0.330 | 0.118 |

## Top 10 questions (subgroups)

| Name | Group | Fields | AP drop |
|---|---|---|---|
| HumanFactors | Human factors | 12 | 0.153 |
| Location | Operations | 14 | 0.067 |
| TrainActivity | Operations | 9 | 0.055 |
| Equipment | Operations | 14 | 0.036 |
| RulesInEffect | Operations | 6 | 0.031 |
| Location Of Person | Personnel | 21 | 0.020 |
| Function | Personnel | 41 | 0.018 |
| MethodsOfOperation | Operations | 8 | 0.012 |
| TypeOfCommunications | Operations | 4 | 0.007 |
| Qualification | Personnel | 15 | 0.007 |

## Top 15 fields

| Name | Group | AP drop |
|---|---|---|
| HumanFactors: Human - Machine Interface | Human factors | 0.086 |
| HumanFactors: Troubleshooting | Human factors | 0.039 |
| Location: Passenger Station | Operations | 0.037 |
| Location: Road Crossing | Operations | 0.030 |
| RulesInEffect: Positive Train Control | Operations | 0.021 |
| TrainActivity: Enroute | Operations | 0.020 |
| Equipment: Number Of Cars | Operations | 0.018 |
| TrainActivity: Passenger Boarding / Disembarking | Operations | 0.014 |
| Equipment: Control Stand Type | Operations | 0.011 |
| Location Of Person: Station Platform | Personnel | 0.008 |
| Equipment: Number In Service | Operations | 0.007 |
| Location Of Person: Locomotive - Cab | Personnel | 0.006 |
| TrainActivity: Pre - Departure | Operations | 0.006 |
| Location: Yard | Operations | 0.006 |
| MethodsOfOperation: Centralized Traffic Control | Operations | 0.006 |

## Most important field per event

| Event | Most important field | AP drop | Test AP |
|---|---|---|---|
| Station Ops | Location: Passenger Station | 0.044 | 0.963 |
| Speed - MAS | Location: Passenger Station | 0.076 | 0.560 |
| Emerg/Penalty Brake | RulesInEffect: Positive Train Control | 0.051 | 0.566 |
| Mechanical (less) | HumanFactors: Human - Machine Interface | 0.234 | 0.664 |
| Signal - OBCS | HumanFactors: Human - Machine Interface | 0.282 | 0.657 |
| Speed - TSR | TrainActivity: Enroute | 0.065 | 0.531 |
