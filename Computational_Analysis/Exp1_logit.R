# Load necessary libraries
library(dplyr)
library(ggplot2)
library(lme4)
library(patchwork)
library(cowplot)

###################### Preprocessing ######################

# Load the data
human_caption <- read.csv('Data/feature_extraction/Exp1_captions/human_caption.csv')
AI_caption_Article <- read.csv('Data/feature_extraction/Exp1_captions/AI_caption_Article.csv')
AI_caption_NoArticle <- read.csv('Data/feature_extraction/Exp1_captions/AI_caption_NoArticle.csv')

# Label AI vs. Human Captions
human_caption$is_AI <- 0
AI_caption_NoArticle$is_AI <- 1
AI_caption_Article$is_AI <- 1

human_vs_article_df <- rbind(human_caption, AI_caption_Article)
human_vs_noarticle_df <- rbind(human_caption, AI_caption_NoArticle)

# Load responses
article_response_s1 <- read.csv('Data/exp1_response_longform/preference_article_response_longform.csv')
article_response_s2 <- read.csv('Data/exp1_response_longform/detection_article_response_longform.csv')

# Load feature data
article_feature <- read.csv('Data/feature_extraction/Exp1_captions/caption_feature_diff_AI_caption_Article.csv') %>%
  rename(img_index = index) %>%
  select(-X, -Human_Article_BERT_Caption_Similarity, -diff_BERT_Recall, -diff_lexical_density, 
         -diff_liwc_articles, -diff_readability, -diff_when_entity_recall, -diff_misc_entity_recall, 
         -diff_liwc_differentiation, -diff_named_entities_who, -diff_named_entities_where, 
         -diff_who_entity_recall, -diff_where_entity_recall)

# Merge features with responses
article_response_feature_s1 <- merge(article_response_s1, article_feature, by = 'img_index', all.x = TRUE)
article_response_feature_s2 <- merge(article_response_s2, article_feature, by = 'img_index', all.x = TRUE)

###################### Logit Analysis ######################

run_logit_model <- function(data) {
  feature_columns <- setdiff(names(data), c("img_index", "response", "index"))
  df <- cbind(
    data %>% select(response, index, img_index) %>% mutate(index = as.factor(index), img_index = as.factor(img_index)),
    as.data.frame(scale(data[feature_columns]))  # Normalize features
  )
  formula <- as.formula(paste('response ~', paste(feature_columns, collapse = ' + '), '+ (1 | index)'))
  model <- glmer(formula, data = df, family = binomial(link = 'logit'))
  return(model)
}

# Reverse responses for preference analysis
article_response_feature_s1_reversed <- article_response_feature_s1
article_response_feature_s1_reversed$response <- ifelse(article_response_feature_s1$response == 0, 1, 0)

# Fit models
article_preference_model <- run_logit_model(article_response_feature_s1_reversed)
article_perceivedAI_model <- run_logit_model(article_response_feature_s2)

run_logistic_analysis <- function(dataframe, target_col, exclude_cols, group_label) {
  predictors <- setdiff(names(dataframe), c(target_col, exclude_cols))
  dataframe <- dataframe %>%
    mutate(across(all_of(predictors), scale)) %>%
    select(all_of(c(target_col, predictors)))
  
  formula <- as.formula(paste(target_col, "~ ."))
  model <- glm(formula, data = dataframe, family = binomial)
  
  odds_ratios <- exp(coef(model))
  conf_intervals <- exp(confint(model))
  
  return(data.frame(
    Feature = names(odds_ratios),
    OR = odds_ratios,
    CI_Lower = conf_intervals[, 1],
    CI_Upper = conf_intervals[, 2],
    Group = group_label
  ) %>% filter(Feature != "(Intercept)"))  # Remove intercept
}

# Run logistic regression for "Actually AI-Generated"
actually_ai_results <- run_logistic_analysis(
  human_vs_article_df,
  target_col = "is_AI",
  exclude_cols = c("X", "caption", "is_Article", "lexical_density",  
                   "readability", "liwc_articles", "liwc_differentiation",  
                   "named_entities", "BERT_Recall", "when_entity_recall",  
                   "misc_entity_recall", "named_entities_who", "named_entities_where",  
                   "who_entity_recall", "where_entity_recall"),
  group_label = "Actually AI-Generated"
)

###################### Extract Model Results for Visualization ######################

extract_model_results <- function(model, group_label, include_features) {
  # Check if model is GLMM (from glmer) or precomputed logistic regression results
  if ("glmerMod" %in% class(model)) {
    odds_ratios <- exp(fixef(model))
    wald_se <- sqrt(diag(vcov(model)))
    conf_intervals <- exp(cbind(
      Estimate = fixef(model),
      CI_Lower = fixef(model) - 1.96 * wald_se,
      CI_Upper = fixef(model) + 1.96 * wald_se
    ))
    
    df <- data.frame(
      Feature = names(odds_ratios),
      OR = odds_ratios,
      CI_Lower = conf_intervals[, "CI_Lower"],
      CI_Upper = conf_intervals[, "CI_Upper"],
      Group = group_label
    )
  } else if ("data.frame" %in% class(model)) {
    df <- model  # Directly use the dataframe (e.g., actually_ai_results)
    df$Group <- group_label
  } else {
    stop("Unsupported model type provided to extract_model_results")
  }
  
  df <- df %>% filter(Feature %in% include_features)
  
  # Convert Odds Ratios to Percentage Change
  df <- df %>% mutate(
    Percentage_Change = (OR - 1) * 100,
    CI_Lower = (CI_Lower - 1) * 100,
    CI_Upper = (CI_Upper - 1) * 100
  )
  
  return(df)
}

# Define features to include for each model type
diff_features <- c("diff_CLIP_Similarity", "diff_proper_noun_recall", "diff_proper_nouns",
                   "diff_liwc_affect", "diff_liwc_past.focus", "diff_liwc_pronouns",
                   "diff_liwc_conjunctions", "diff_liwc_prepositions")
actual_features <- c("CLIP_Similarity", "proper_noun_recall", "proper_nouns",
                     "liwc_affect", "liwc_past.focus", "liwc_pronouns",
                     "liwc_conjunctions", "liwc_prepositions")

# Combine results from all models
plot_data <- bind_rows(
  extract_model_results(article_preference_model, "Less Preferred", diff_features),
  extract_model_results(article_perceivedAI_model, "Perceived AI", diff_features),
  extract_model_results(actually_ai_results, "Actually AI-Generated", actual_features) # already a df
) %>%
  mutate(
    Group = factor(Group, levels = c("Perceived AI", "Less Preferred", "Actually AI-Generated")),
    Category = case_when(
      Feature %in% c("diff_CLIP_Similarity", "diff_proper_noun_recall", "CLIP_Similarity", "proper_noun_recall") ~ "Informational",
      Feature %in% c("diff_proper_nouns", "proper_nouns") ~ "Informational",
      TRUE ~ "Linguistic"
    ),
    Feature = recode(Feature,
                     "diff_CLIP_Similarity" = "CLIP Similarity",
                     "diff_proper_noun_recall" = "Proper Nouns Recall",
                     "diff_proper_nouns" = "Proper Nouns",
                     "diff_liwc_affect" = "Affect Word",
                     "diff_liwc_past.focus" = "Past Focus Word",
                     "diff_liwc_pronouns" = "Pronouns",
                     "diff_liwc_conjunctions" = "Conjunctions",
                     "diff_liwc_prepositions" = "Prepositions",
                     "CLIP_Similarity" = "CLIP Similarity",
                     "proper_noun_recall" = "Proper Nouns Recall",
                     "proper_nouns" = "Proper Nouns",
                     "liwc_affect" = "Affect Word",
                     "liwc_past.focus" = "Past Focus Word",
                     "liwc_pronouns" = "Pronouns",
                     "liwc_conjunctions" = "Conjunctions",
                     "liwc_prepositions" = "Prepositions"
    ),
    Feature = factor(Feature, levels = rev(c(
      "CLIP Similarity", "Proper Nouns Recall", "Proper Nouns",
      "Affect Word", "Past Focus Word", "Pronouns", "Conjunctions", "Prepositions"
    ))),
    shape_id = ifelse(Group == "Actually AI-Generated", 4, "Dot")
  )

###################### Create Plots ######################

x_axis_limits <- c(-100, 200)  # Both plots have the same range

#group_colors <- c("Less Preferred" = "white", 
#                  "Perceived AI" = "white", 
#                  "Actually AI-Generated" = "#E69F00")

group_colors <- c(
  "Less Preferred" = "#377eb8",   # Blue
  "Perceived AI" = "#e41a1c",     # Red
  "Actually AI-Generated" = "#E69F00"   # Orange (same as current)
)

ci_linetypes <- c(
  "Less Preferred" = "solid",
  "Perceived AI"   = "11"
)

dodge_position <- position_dodge2(width = 0.6, padding = 0.5)
dodge_position2 <- position_dodge2(width = 0.01, padding = 0.5)

# Left plot: Informational Features
info_plot <- ggplot(filter(plot_data, Category == "Informational"),
                    aes(x = Feature, y = Percentage_Change, color = Group, shape = factor(shape_id))) +
  geom_point(size = 4, stroke = 1.5, position = dodge_position2) +
  geom_text(
    aes(
      label = paste0(ifelse(Percentage_Change > 0, "+", ""), round(Percentage_Change, 1), "%"),
      vjust = case_when(
        Group == "Less Preferred" ~ -2,
        Group == "Perceived AI" ~ 2.5,
        Group == "Actually AI-Generated" ~ -3
      )
    ),
    position = dodge_position2,
    size = 6,
    show.legend = FALSE
  )+
  geom_errorbar(data = filter(plot_data, Category == "Informational", Group != "Actually AI-Generated"),
                aes(ymin = CI_Lower, ymax = pmin(CI_Upper, 400), linetype = Group),
                width = 0.3, position = dodge_position, size = 1) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
  coord_flip() +
  scale_shape_manual(values = c("16" = 16, "4" = 4)) +
  scale_color_manual(values = group_colors) +
  scale_linetype_manual(values = ci_linetypes) +
  scale_y_continuous(limits = x_axis_limits, breaks = seq(-100, 300, by = 50)) +
  theme_minimal(base_size = 24) +
  labs(title = "     Informational Cues", x = "", y = "") +
  theme(
    legend.position = "none",
    axis.text.y = element_text(hjust = 1,size = 24),
    plot.margin = margin(10, 20, 10, 10)
  )



# Right plot: AI Linguistic Markers
linguistic_plot <- ggplot(filter(plot_data, Category == "Linguistic"),
                          aes(x = Feature, y = Percentage_Change, color = Group, shape = factor(shape_id))) +
  geom_point(size = 4, stroke = 1.5, position = dodge_position2) +
  geom_text(
    aes(
      label = paste0(ifelse(Percentage_Change > 0, "+", ""), round(Percentage_Change, 1), "%"),
      vjust = case_when(
        Group == "Less Preferred" ~ -2,
        Group == "Perceived AI" ~ 2.5,
        Group == "Actually AI-Generated" ~ -2
      )
    ),
    position = dodge_position2,
    size = 6,
    show.legend = FALSE
  )+
  geom_errorbar(
    data = filter(plot_data, Category == "Linguistic", Group != "Actually AI-Generated"),
    aes(ymin = pmin(CI_Lower, 300), ymax = pmin(CI_Upper, 400), linetype = Group),
    width = 0.3,
    position = dodge_position,
    size = 1
  ) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
  coord_flip() +
  scale_shape_manual(values = c("16" = 16, "4" = 4)) +
  scale_color_manual(values = group_colors) +
  scale_linetype_manual(values = ci_linetypes) +
  scale_y_continuous(limits = x_axis_limits, breaks = seq(-100, 300, by = 50)) +
  theme_minimal(base_size = 24) +
  labs(title = "     AI Linguistic Markers", x = "", y = "") +
  theme(
    legend.position = "none",
    axis.text.y = element_text(hjust = 1,size = 24),
    plot.margin = margin(10, 10, 10, 20)
  )

###################### Create Custom Legend ######################

legend_labels <- c("Less Preferred", "Perceived AI", "Actually AI-Generated")

custom_legend <- ggplot(
  data.frame(Group = legend_labels, x = 1, y = 1),
  aes(x = x, y = y, color = Group, shape = Group, linetype = Group)
) +
  geom_line(size = 1.5) +
  geom_point(size = 4, stroke = 1.5) +
  scale_color_manual(values = group_colors) +
  scale_shape_manual(values = c(
    "Less Preferred" = NA,          # line only
    "Perceived AI" = NA,            # line only
    "Actually AI-Generated" = 4     # X only
  )) +
  scale_linetype_manual(values = c(
    "Less Preferred" = "solid",
    "Perceived AI" = "11",
    "Actually AI-Generated" = "blank"
  )) +
  theme_void() +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(size = 22)
  )

###################### Arrange Final Layout with Shared X-Axis Label ######################

combined_plots <- plot_grid(linguistic_plot, info_plot, ncol = 2, rel_widths = c(1, 1))

shared_x_label <- ggdraw() +  
  draw_label(
    "Change in Probability of Selecting AI-Generated Captions (%)", 
    size = 22, hjust = 0.5
  )

final_layout <- plot_grid(combined_plots, shared_x_label, custom_legend, ncol = 1, rel_heights = c(4, 0.3, 0.2))

# Display final plot
print(final_layout)
ggsave("plot/final_caption_probability_change_plot_color.png", final_layout, 
       width = 20, height = 9.5, units = "in", dpi = 300, bg = "white")