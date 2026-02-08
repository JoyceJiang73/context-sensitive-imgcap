# Load necessary libraries
library(dplyr)
library(ggplot2)
library(lme4)
library(patchwork)
library(cowplot)

###################### Preprocessing ######################

# Load the data

human_caption <- read.csv('Data/feature_extraction/Exp2_captions/human_caption.csv')
AI_caption_NoArticle <- read.csv('Data/feature_extraction/Exp2_captions/AI_caption_NoArticle.csv')
AI_caption_Article <- read.csv('Data/feature_extraction/Exp2_captions/AI_caption_Article.csv')
AI_caption_selected_context <- read.csv('Data/feature_extraction/Exp2_captions/AI_selected_context_df.csv')
AI_caption_mismatched_context <- read.csv('Data/feature_extraction/Exp2_captions/AI_mismatched_context_df.csv')

# Label AI vs. Human Captions
human_caption$is_AI <- 0
AI_caption_NoArticle$is_AI <- 1
AI_caption_Article$is_AI <- 1
AI_caption_selected_context$is_AI <- 1
AI_caption_mismatched_context$is_AI <- 1

human_vs_article_df <- rbind(human_caption, AI_caption_Article)
human_vs_noarticle_df <- rbind(human_caption, AI_caption_NoArticle)
human_vs_selected_context_df <- rbind(human_caption, AI_caption_selected_context)
human_vs_mismatched_context_df <- rbind(human_caption, AI_caption_mismatched_context)

# Load feature data
article_feature <- read.csv('Data/feature_engineering/Study2_AI_caption_Article.csv') %>%
  rename(img_index = index) %>%
  select(-X, -Human_Article_BERT_Caption_Similarity, -diff_BERT_Recall, -diff_lexical_density, 
         -diff_liwc_articles, -diff_readability, -diff_when_entity_recall, -diff_misc_entity_recall, 
         -diff_liwc_differentiation, -diff_named_entities_who, -diff_named_entities_where, 
         -diff_who_entity_recall, -diff_where_entity_recall)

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

# Fit models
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

actually_ai_results_no_article <- run_logistic_analysis(
  human_vs_noarticle_df,
  target_col = "is_AI",
  exclude_cols = c("X", "caption", "is_Article", "lexical_density",  
                   "readability", "liwc_articles", "liwc_differentiation",  
                   "named_entities", "BERT_Recall", "when_entity_recall",  
                   "misc_entity_recall", "named_entities_who", "named_entities_where",  
                   "who_entity_recall", "where_entity_recall"),
  group_label = "Actually AI-Generated"
)

actually_ai_results_selected_context <- run_logistic_analysis(
  human_vs_selected_context_df,
  target_col = "is_AI",
  exclude_cols = c("X", "caption", "is_Article", "lexical_density",  
                   "readability", "liwc_articles", "liwc_differentiation",  
                   "named_entities", "BERT_Recall", "when_entity_recall",  
                   "misc_entity_recall", "named_entities_who", "named_entities_where",  
                   "who_entity_recall", "where_entity_recall"),
  group_label = "Actually AI-Generated"
)

actually_ai_results_mismatched_context <- run_logistic_analysis(
  human_vs_mismatched_context_df,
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
plot_data_stimuli <- bind_rows(
  extract_model_results(actually_ai_results, "Full Article", actual_features),
  extract_model_results(actually_ai_results_selected_context, "Local Context", actual_features),
  extract_model_results(actually_ai_results_mismatched_context, "Shuffled Context", actual_features),
  extract_model_results(actually_ai_results_no_article, "No Context", actual_features),
) %>%
  mutate(
    Group = factor(Group, levels = c("No Context", "Shuffled Context", "Local Context", "Full Article")),
    Category = case_when(
      Feature %in% c("diff_CLIP_Similarity", "diff_proper_noun_recall", "CLIP_Similarity", "proper_noun_recall") ~ "Informational Features - Alignment",
      Feature %in% c("diff_proper_nouns", "proper_nouns") ~ "Informational Features - Concreteness",
      TRUE ~ "AI Linguistic Markers"
    ),
    Feature = recode(Feature,
                     "CLIP_Similarity" = "CLIPScore",
                     "proper_noun_recall" = "Proper Noun Recall",
                     "proper_nouns" = "Proper Nouns",
                     "liwc_affect" = "Affect Word",
                     "liwc_past.focus" = "Past Focus Word",
                     "liwc_pronouns" = "Pronouns",
                     "liwc_conjunctions" = "Conjunctions",
                     "liwc_prepositions" = "Prepositions"
    ),
    Feature = factor(Feature, levels = rev(c(
      "CLIPScore", "Proper Noun Recall", "Proper Nouns",
      "Affect Word", "Past Focus Word", "Pronouns", "Conjunctions", "Prepositions"
    )))
  )
###################### Create Plots ######################

x_axis_limits <- c(-100, 400)  # Both plots have the same range

#group_colors <- c("Less Preferred" = "#F8766D", 
#                  "Perceived AI" = "#00BFC4", 
#                  "Actually AI-Generated" = "#E69F00")

#group_colors <- c("Full Article" = "#E69F00",
#                  "Local Context" = "#C7A317",
#                  "Shuffled Context" = "#C28280",
#                  "No Context" = "#DEB887")

group_colors <- c("Full Article" = "#E69F00",
                  "Local Context" = "darkgreen",
                  "Shuffled Context" = "darkred",
                  "No Context" = "transparent")

group_shapes <- c(
  "Full Article"     = 4,  # filled circle
  "Local Context"    = 17,  # filled triangle
  "Shuffled Context" = 15,  # filled square
  "No Context"       = 4    # x (outline-only)
)

# Left plot: Informational Features
info_plot <- ggplot(filter(plot_data_stimuli, Category != "AI Linguistic Markers"), 
                    aes(x = Feature, y = Percentage_Change, color = factor(Group))) +
  geom_point(size = 3.5, aes(shape = factor(Group)), stroke = 1.5, position = position_dodge(width = 0.5)) +
  scale_shape_manual(values = group_shapes)+
  geom_text(
    aes(
      label = paste0(ifelse(Percentage_Change > 0, "+", ""), round(Percentage_Change, 1), "%"),
      vjust = case_when(
        Group == "Full Article" ~ -3,
        Group == "Local Context" ~ 2.5,
        Group == "Shuffled Context" ~ 4
      )
    ),
    position = dodge_position2,
    size = 6,
    show.legend = FALSE
  )+
#  geom_errorbar(aes(ymin = CI_Lower, ymax = pmin(CI_Upper, 400)), width = 0.3, 
#                position = position_dodge(width = 0.5), size = 1) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
  coord_flip() +
  scale_y_continuous(limits = x_axis_limits, breaks = seq(-100, 300, by = 50)) +  
  scale_color_manual(values = group_colors)+
  theme_minimal(base_size = 24) +
  labs(title = "     Informational Cues", x = "", y = "") +  
  theme(
    legend.position = "none",
    axis.text.y = element_text(hjust = 1,size = 24),
    plot.margin = margin(10, 20, 10, 10)
  )

# Right plot: AI Linguistic Markers
linguistic_plot <- ggplot(filter(plot_data_stimuli, Category == "AI Linguistic Markers"), 
                          aes(x = Feature, y = Percentage_Change, color = factor(Group))) +
  #geom_point(size = 3, position = position_dodge(width = 0.5)) +
  geom_point(size = 3.5, aes(shape = factor(Group)), stroke = 1.5, position = position_dodge(width = 0.5)) +
  scale_shape_manual(values = group_shapes)+
  geom_text(
    aes(
      label = paste0(ifelse(Percentage_Change > 0, "+", ""), round(Percentage_Change, 1), "%"),
      vjust = case_when(
        Group == "Full Article" ~ -2,
        Group == "Local Context" ~ 2,
        Group == "Shuffled Context" ~ 3.5
      )
    ),
    position = dodge_position2,
    size = 6,
    show.legend = FALSE
  )+
  #geom_errorbar(aes(ymin = pmin(CI_Lower, 300), ymax = pmin(CI_Upper, 400)), width = 0.3, 
  #             position = position_dodge(width = 0.5), size = 1) +  
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
  coord_flip() +
  scale_y_continuous(limits = x_axis_limits, breaks = seq(-100, 300, by = 50)) +  
  scale_color_manual(values = group_colors)+
  theme_minimal(base_size = 24) +
  labs(title = "     AI Linguistic Markers", x = "", y = "") +
  theme(
    legend.position = "none",
    axis.text.y = element_text(hjust = 1,size = 24),
    plot.margin = margin(10, 10, 10, 20)
  )

###################### Create Custom Legend ######################

legend_labels <- c("Less Preferred", "Perceived AI", "Actually AI-Generated")
legend_labels_stimuli <- c("Full Article", "Local Context", "Shuffled Context")

custom_legend <- ggplot(data.frame(Group = legend_labels_stimuli, x = 1, y = 1), aes(x = x, y = y, color = Group, shape = Group)) +
  geom_point(size = 4, stroke = 1.5) +
  #geom_line(aes(group = Group), size = 1.5) +
  scale_color_manual(values = group_colors) +
  scale_shape_manual(values = group_shapes) +
  theme_void() +
  theme(legend.position = "bottom", legend.title = element_blank(), legend.text = element_text(size = 22))


###################### Arrange Final Layout with Shared X-Axis Label ######################

combined_plots <- plot_grid(linguistic_plot, info_plot, ncol = 2, rel_widths = c(1, 1))

shared_x_label <- ggdraw() +  
  draw_label(
   # "Change in Probability of Selecting AI-Generated Captions (%)", 
    "Change in Probability of Captions Being AI-Generated Across Generation Strategies (%)", 
    size = 22, hjust = 0.5
  )

final_layout <- plot_grid(combined_plots, shared_x_label, custom_legend, ncol = 1, rel_heights = c(4, 0.3, 0.2))

# Display final plot
print(final_layout)
ggsave("plot/coefficient analysis/caption_generation_v3.png", final_layout, 
       width = 20, height = 9, units = "in", dpi = 300, bg = "white")



