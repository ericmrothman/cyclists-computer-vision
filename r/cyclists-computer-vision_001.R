library(tidyverse)

# Run from the repo root. These are the numbers behind docs/data/*.csv.
crossings <- readr::read_csv("data/output/events.csv")

wrong_way_crossings <- crossings %>%
  filter(direction == "wrong")

wrong_way_crossing_percentages <- crossings %>%
            group_by(bike_type) %>%
            summarise(crossings_total = n()) %>%
            left_join(
              wrong_way_crossings %>%
              group_by(bike_type) %>%
              summarise(crossings_wrong = n()),
              by = "bike_type"
              ) %>%
            mutate(
              crossings_wrong = replace_na(crossings_wrong, 0),
              pct_wrong_way = 100 * crossings_wrong / crossings_total
              )

phone_crossings <- crossings %>%
    filter(phone_flag == TRUE) %>%
    group_by(bike_type) %>%
    summarise(phone_crossings_total = n())

phone_crossing_rates <- wrong_way_crossing_percentages %>%
  left_join(phone_crossings, by = "bike_type") %>%
  mutate(
    phone_crossings_total = replace_na(phone_crossings_total, 0),
    pct_phone = 100 * phone_crossings_total / crossings_total
  )

phone_crossing_rates <- phone_crossing_rates %>%
  filter(!is.na(bike_type))

phone_crossing_rates <- phone_crossing_rates %>%
  filter(bike_type != "unsure")
