# rq3_importance: which coded fields matter most

- XGBoost on the 249 coded fields, tuned per event on validation (same as RQ1).
- Seeds 42, 43, 44; numbers are the average over the seeds. The split always uses seed 42.
- Each field, question (subgroup) or group is shuffled 5 times in the test set; the table shows how much test AP drops on average. Bigger = more important.
- Groups are shuffled as a whole, so a group's drop can be larger than the sum of its fields (fields in a group can stand in for each other).

## AP drop by group (average over the six events)

| Name | Fields | AP drop |
|---|---|---|
| Operations | 101 | 0.273 |
| Human factors | 12 | 0.150 |
| Personnel | 102 | 0.095 |
| Environment | 34 | 0.008 |

## AP drop by group, per event

| Event | Environment | Human factors | Operations | Personnel |
|---|---|---|---|---|
| Station Ops | 0.002 | 0.003 | 0.503 | 0.083 |
| Speed - MAS | 0.003 | 0.044 | 0.237 | 0.092 |
| Emerg/Penalty Brake | 0.027 | 0.010 | 0.295 | 0.124 |
| Mechanical (less) | 0.008 | 0.418 | 0.099 | 0.043 |
| Signal - OBCS | -0.002 | 0.369 | 0.168 | 0.101 |
| Speed - TSR | 0.008 | 0.053 | 0.338 | 0.125 |

## Top 10 questions (subgroups)

| Name | Group | Fields | AP drop |
|---|---|---|---|
| HumanFactors | Human factors | 12 | 0.150 |
| Location | Operations | 14 | 0.067 |
| TrainActivity | Operations | 9 | 0.056 |
| Equipment | Operations | 14 | 0.035 |
| RulesInEffect | Operations | 6 | 0.033 |
| Function | Personnel | 41 | 0.019 |
| Location Of Person | Personnel | 21 | 0.019 |
| MethodsOfOperation | Operations | 8 | 0.010 |
| TypeOfOperation | Operations | 9 | 0.007 |
| TypeOfCommunications | Operations | 4 | 0.007 |

## Top 15 fields

| Name | Group | AP drop |
|---|---|---|
| HumanFactors: Human - Machine Interface | Human factors | 0.085 |
| HumanFactors: Troubleshooting | Human factors | 0.040 |
| Location: Passenger Station | Operations | 0.035 |
| Location: Road Crossing | Operations | 0.031 |
| RulesInEffect: Positive Train Control | Operations | 0.022 |
| Equipment: Number Of Cars | Operations | 0.019 |
| TrainActivity: Enroute | Operations | 0.019 |
| TrainActivity: Passenger Boarding / Disembarking | Operations | 0.014 |
| Equipment: Control Stand Type | Operations | 0.010 |
| Location Of Person: Station Platform | Personnel | 0.007 |
| Function: Engineer | Personnel | 0.007 |
| Equipment: Number In Service | Operations | 0.007 |
| MethodsOfOperation: Centralized Traffic Control | Operations | 0.005 |
| Location: Yard | Operations | 0.005 |
| TypeOfCommunications: Radio | Operations | 0.005 |

## Most important field per event

| Event | Most important field | AP drop | Test AP |
|---|---|---|---|
| Station Ops | Location: Passenger Station | 0.045 | 0.962 |
| Speed - MAS | Location: Passenger Station | 0.074 | 0.553 |
| Emerg/Penalty Brake | Location: Road Crossing | 0.055 | 0.572 |
| Mechanical (less) | HumanFactors: Human - Machine Interface | 0.231 | 0.660 |
| Signal - OBCS | HumanFactors: Human - Machine Interface | 0.278 | 0.646 |
| Speed - TSR | TrainActivity: Enroute | 0.054 | 0.533 |
