"""Korean linked TB–HIV cohort registration counts used in the external comparison."""
CHUNG = "https://doi.org/10.5588/ijtld.25.0756"
JEONG = "https://doi.org/10.4178/epih.e2025071"
# Chung et al. report both endpoints and the total in their abstract. Annual
# all-TB denominators for these patient counts are not given there. The full
# cohort comprises 373,812 patients and 375,440 episodes (Jeong et al.).
PERIODS = ((2011, 2011, 120, None), (2022, 2022, 35, None),
           (2011, 2022, 931, 373812))
