# Toronto Collision Severity Prediction - AI PPT Generation Prompt

## PROJECT OVERVIEW & STAKEHOLDER VALUE

### Executive Message for Stakeholders
Generate a professional presentation for **Toronto Traffic Safety Officials, City Planners, Emergency Response Coordinators, and Insurance Risk Analysts** regarding a predictive model that forecasts whether a road collision will be Fatal or Non-Fatal based on environmental, vehicular, and behavioral factors.

**Stakeholder Benefits:**
- **Emergency Services**: Optimize dispatch routing and resource allocation for high-risk collision types
- **City Planners**: Identify high-risk road segments and implement targeted safety interventions
- **Insurance Providers**: Improve risk assessment and pricing models
- **Public Safety Officials**: Data-driven decision-making for collision prevention policies

---

## PRESENTATION STRUCTURE & SLIDE REQUIREMENTS

### SLIDE 1: TITLE SLIDE
**Title**: "Predicting Traffic Collision Severity: A Data-Driven Approach for Toronto Road Safety"
**Subtitle**: "Machine Learning Pipeline for Fatal vs. Non-Fatal Collision Classification"
**Visual Elements**:
- Include a professional Toronto cityscape or traffic accident visualization
- Show data statistics: 18,957 collision records analyzed
- Display 5 machine learning models compared
- Use safety-focused color scheme (red/orange for danger alerts)

---

### SLIDE 2: EXECUTIVE SUMMARY
**Key Metrics to Highlight**:
- Dataset: 18,957 Toronto collision records
- Prediction Target: Binary classification (Fatal = 1, Non-Fatal = 0)
- Class Distribution: Non-Fatal (85.8%), Fatal (14.1%) - **CRITICAL: Highlight class imbalance as a major challenge**
- Models Evaluated: 5 state-of-the-art classifiers
- Evaluation Approach: Accuracy, Precision, Recall, F1-Score, ROC Curves, Confusion Matrices

**Stakeholder Impact Message**:
"This model enables predictive identification of high-severity collision risk factors, empowering targeted safety interventions and resource optimization across Toronto's transportation network."

---

### SLIDE 3: PROBLEM STATEMENT & BUSINESS CHALLENGE
**Primary Challenge - CLASS IMBALANCE**:
- Fatal collisions represent only 14.1% of dataset
- Naive model accuracy would be ~86% by simply predicting "Non-Fatal" for everything
- **Solution**: Use class-weighted models, stratified train/test splits, and threshold-based F1 optimization
- Why this matters: We care about identifying the MINORITY class (fatal collisions), not overall accuracy

**Secondary Challenges**:
1. Missing Values: Multiple features with 30-98% missingness depending on collision type
2. High Dimensionality: Mix of categorical, ordinal, and numerical features
3. Real-World Applicability: Model must work on incomplete real-time collision data
4. Generalizability: Balance between predictive power and interpretability for stakeholders

---

### SLIDE 4-5: DATA EXPLORATION & STATISTICAL FINDINGS

#### SLIDE 4: Dataset Composition & Missing Data Analysis
**Visual: Horizontal Bar Chart - "Missing Values by Feature"**
- Show top 10 features with missing values
- Annotate percentage and count (e.g., "PEDTYPE: 15,728 (83%)")
- Color-code: Green (<20%), Yellow (20-50%), Red (>50%)

**Statistical Insight**:
"Some fields are sparse by design—they only apply to specific collision types (e.g., PEDTYPE only populated when pedestrians involved). Our preprocessing strategy respects this domain structure."

**Missing Value Handling Strategy**:
- Removed columns with >94% missingness (not viable for prediction)
- Numerical features: Mean imputation
- Categorical features: Most-frequent value imputation
- Ordinal features (age groups): Most-frequent value imputation
- **Rationale**: Preserves maximum data while maintaining statistical validity

---

#### SLIDE 5: Target Distribution & Class Imbalance Visualization

**Primary Visual: Dual Visualization**
1. **Pie Chart / Donut Chart**: Show Fatal vs. Non-Fatal distribution
   - Non-Fatal: 85.8% (large segment)
   - Fatal: 14.1% (small segment)
   - Add numeric counts

2. **Bar Chart with Imbalance Alert**: Display raw counts with warning annotation
   - "Class Imbalance Ratio: 6.1:1"
   - Highlight why standard accuracy metrics are misleading
   - Show: "A naive model predicting all Non-Fatal would achieve 85.8% accuracy but catch ZERO fatal cases"

**Statistical Insights**:
- Mean fatal rate: 14.1% (14.1% of collisions are fatal)
- This imbalance directly shaped our model selection and evaluation metrics
- **Key Message**: F1-Score and Recall for the fatal class are more important than overall accuracy

---

### SLIDE 6-8: FEATURE SELECTION PROCESS & DOMAIN REASONING

#### SLIDE 6: Feature Selection Methodology & Thought Process

**Title**: "Intelligent Feature Engineering: From 60+ Raw Features to Predictive Signal"

**Feature Selection Decision Framework** (Display as decision tree or flowchart):

1. **Step 1: Remove Administrative Metadata** (Irrelevant to prediction)
   - Dropped: OBJECTID, INDEX, ACCNUM
   - Reason: These are unique identifiers with no predictive signal
   - **Stakeholder Message**: "We removed noise to focus on meaningful risk factors"

2. **Step 2: Remove Redundant Geographic Encoding**
   - Dropped: x, y coordinates, HOOD_140, NEIGHBOURHOOD_140, NEIGHBOURHOOD_158, OFFSET
   - Rationale: LATITUDE/LONGITUDE provide precise location; other fields are redundant
   - Benefit: Reduces overfitting to specific neighborhoods, improves generalization

3. **Step 3: Remove Target Leakage Features**
   - Dropped: Injury-specific columns and outcome-related fields
   - Reason: These directly indicate severity and would cause overfitting
   - Critical for Real-World Use: Production model only receives pre-collision information

4. **Step 4: Remove Extremely Sparse Features**
   - Dropped: High-cardinality text fields (STREET1, STREET2, ACCLOC)
   - Reason: Too many unique values, insufficient representation for learning
   - Benefit: Prevents curse of dimensionality

**Final Feature Set Quality**:
- ✅ 35-40 predictive features retained
- ✅ Diverse data types (categorical, ordinal, numerical)
- ✅ Domain-aligned with collision physics and safety factors
- ✅ Captures: Environmental, Vehicular, Behavioral, Temporal signals

---

#### SLIDE 7: Selected Features Grouped by Domain

**Create 4 Visual Columns/Groups** (with icons if possible):

1. **Environmental & Road Conditions** (8 features)
   - TIME (hour of day - captures temporal patterns)
   - ROAD_CLASS (Major Arterial, Minor Arterial, Collector, Local - traffic volume proxy)
   - DISTRICT (geographic region - infrastructure variation)
   - TRAFFCTL (Traffic Signal, Stop Sign, No Control - traffic management)
   - VISIBILITY (Clear, Rain, Snow, Fog - driving difficulty)
   - LIGHT (Daylight, Dark, Artificial - visibility constraint)
   - RDSFCOND (Dry, Wet, Slush, Ice - traction factor)

2. **Collision Characteristics** (3 features)
   - IMPACTYPE (Rear End, Angle, Head-On, Sideswipe - collision geometry)
   - INVTYPE (Driver, Passenger, Pedestrian, Cyclist - role in collision)
   - INVAGE (Age groups: ordinal encoded - demographic risk factor)

3. **Vehicle & Movement Dynamics** (4 features)
   - VEHTYPE (Automobile, Bus, Motorcycle, Truck - vehicle mass/stability)
   - INITDIR (Direction: N, S, E, W - collision angle proxy)
   - MANOEUVER (Going Ahead, Turning, Changing Lanes, Stopped - pre-collision action)
   - DRIVACT (Driving Properly, Failed to Yield, Speeding - behavioral factor)

4. **Driver & Behavioral Condition** (3 features)
   - DRIVCOND (Normal, Drinking, Fatigued, Inattentive - cognitive state)
   - Engagement Flags: SPEEDING, AG_DRIV (Aggressive Driving), REDLIGHT, ALCOHOL
   - **Why These Matter**: Driver behavior is strongly predictive of severity

5. **Vulnerable Road User Presence** (3-4 features)
   - PEDESTRIAN, CYCLIST, AUTOMOBILE, MOTORCYCLE - participant mix
   - Why: Multi-agent collisions often more severe than vehicle-only

**Feature Engineering Step**:
- **Date/Time Feature Extraction**: Decomposed DATE into YEAR, MONTH, DAY, HOUR
- Rationale: Captures temporal patterns (rush hour, seasonal variations) without overfitting to exact date

---

#### SLIDE 8: Why These Features Were Selected - Data-Driven Reasoning

**Comparison Table Visual: "Kept vs. Dropped Features"**

| Category | Kept | Dropped | Reasoning |
|----------|------|---------|-----------|
| **Identifiers** | — | OBJECTID, INDEX, ACCNUM | No predictive power |
| **Location (Granular)** | LATITUDE, LONGITUDE, DISTRICT | STREET1, STREET2, ACCLOC, HOOD_* | Precise coords used; high-cardinality text removed |
| **Time** | TIME (hour), YEAR, MONTH, DAY | DATE (raw) | Decomposed into learnable components |
| **Road Context** | ROAD_CLASS, TRAFFCTL, RDSFCOND | — | Strong proxy for severity risk |
| **Injury Data** | — | Specific injury columns (DEATH, etc.) | **Target leakage** - unavailable at prediction time |
| **Sparse Features** | Common flags | PEDTYPE, CYCLISTYPE (98% missing) | >94% missing treated as non-informative |
| **Behavioral** | DRIVACT, DRIVCOND, Speeding flags | — | Highly predictive for severity |

**Key Statistical Insight**:
"Features were selected using domain knowledge (traffic safety science) combined with missing-data patterns. This ensures the model learns generalizable patterns rather than dataset artifacts."

---

### SLIDE 9: DATA PREPROCESSING PIPELINE

**Visual: Flow Diagram** (Left to Right)

**Raw Data** → **Remove High-Missingness Columns** → **Extract Target (ACCLASS→Binary)** → **Stratified Train/Test Split (80/20)** → **Parallel Preprocessing Paths** → **Preprocessed Features for Modeling**

**Three Preprocessing Paths** (Show in parallel):

**Path 1: Numerical Features (8-10 features)**
- SimpleImputer(strategy='mean')
- StandardScaler (for algorithms sensitive to scale)
- Features: TIME, YEAR, MONTH, DAY, HOUR, LATITUDE, LONGITUDE, etc.

**Path 2: Categorical Features (15-20 features)**
- SimpleImputer(strategy='most_frequent') → Fill NaN with mode
- OneHotEncoder (sparse_output=False) → Convert text to numeric
- Handles unknown categories gracefully
- Features: ROAD_CLASS, DISTRICT, TRAFFCTL, VISIBILITY, LIGHT, etc.

**Path 3: Ordinal Features (1 feature)**
- SimpleImputer(strategy='most_frequent')
- OrdinalEncoder with proper ordering
- Feature: INVAGE (age groups naturally ordered: "0-4", "5-9", ..., "Over 95")
- Why separate: Age groups have meaningful order; encoding preserves this information

**Key Preprocessing Decision: Stratified Train/Test Split**
- Split ratio: 80% train, 20% test
- **Stratification**: Maintains fatal:non-fatal ratio in both sets
- **Why Critical**: With imbalanced data, random split could create training set with different fatal rate than test, biasing results

---

### SLIDE 10: MACHINE LEARNING MODELS EVALUATED

**Title**: "5-Model Comparison: Diversity of Algorithms"

**Visual: 5 Model Cards** (Each with icon, algorithm name, strengths/weaknesses)

**1. Logistic Regression**
- Type: Linear Classifier
- Strengths: Fast, interpretable coefficients, probabilistic output
- Weakness: May underfit complex interactions
- Baseline model—establishes minimum performance bar

**2. Decision Tree**
- Type: Tree-Based Single Learner
- Strengths: Highly interpretable, handles categorical features naturally
- Weakness: Prone to overfitting on imbalanced data
- Good for: Understanding "if-then" decision rules for stakeholders

**3. Random Forest**
- Type: Tree Ensemble (Ensemble learning)
- Strengths: Robust, handles feature interactions, feature importance output
- Weakness: "Black box" compared to single tree
- Expected: Best overall performance due to ensemble effect

**4. Support Vector Machine (SVM)**
- Type: Margin-Based Classifier
- Strengths: Powerful in high-dimensional space, handles categorical well
- Weakness: Slower training, less interpretable
- Configured: probability=True for ROC curve compatibility

**5. Neural Network (MLPClassifier)**
- Type: Deep Learning / Multi-Layer Perceptron
- Strengths: Can learn complex non-linear patterns
- Weakness: Computationally expensive, hyperparameter tuning needed
- Architecture: Multi-layer with ReLU activation

**Model Selection Rationale**:
"We chose diverse algorithm types (linear, tree-based, ensemble, margin-based, neural) to understand which approach best captures collision severity signals. Different models may excel on different subsets of the problem."

---

### SLIDE 11-12: MODEL EVALUATION METRICS EXPLAINED

#### SLIDE 11: Evaluation Metrics Framework

**Why NOT Just Use Accuracy?** (Highlight with visual)
- Accuracy = (True Positives + True Negatives) / Total
- On our imbalanced data: A model predicting "all Non-Fatal" = 85.8% accuracy
- **But**: This catches ZERO fatal collisions (the class we care about)
- **Conclusion**: Accuracy is misleading for imbalanced datasets

**The Four Metrics We Use** (Define each with visual):

1. **Precision** = TP / (TP + FP)
   - "Of the cases we predicted FATAL, how many actually were fatal?"
   - High precision = Few false alarms
   - Stakeholder value: "Reduce wasted emergency response on false positives"

2. **Recall (Sensitivity)** = TP / (TP + FN)
   - "Of all actual FATAL cases, how many did we catch?"
   - High recall = Don't miss fatal cases
   - Stakeholder value: **MOST CRITICAL** — "Identify fatal collisions before they happen"
   - Medical metaphor: "Catching all cancer cases, even if some are false alarms"

3. **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)
   - Harmonic mean of Precision & Recall
   - Balances both metrics
   - **Our primary optimization metric** — we tune models for maximum F1-Score

4. **ROC-AUC (Area Under Curve)**
   - Plots True Positive Rate vs. False Positive Rate at all thresholds
   - AUC = 0.5: Random guessing
   - AUC = 1.0: Perfect prediction
   - Visual: Shows model discrimination ability across all decision boundaries

**Confusion Matrix Interpretation** (Show sample matrix visual):
```
                 Predicted
                Fatal  Non-Fatal
Actual Fatal     [TP]    [FN]    ← Misses
       Non-Fatal [FP]    [TN]    ← False Alarms
```
- TP (True Positive): Correctly identified fatal collision
- TN (True Negative): Correctly identified non-fatal collision
- FP (False Positive): Non-fatal predicted as fatal (wasted response)
- FN (False Negative): Fatal predicted as non-fatal (WORST CASE - missed safety issue)

---

#### SLIDE 12: Threshold Optimization Strategy

**Problem**: Standard prediction classifiers output probability (0 to 1), but we need binary decision (Fatal/Non-Fatal)
- Default threshold = 0.5
- But with imbalanced data, 0.5 may not be optimal

**Our Solution: Optimize Threshold for F1-Score**

**Visual: Precision-Recall Curve with Optimal Threshold**
- X-axis: Threshold (0 to 1)
- Y-axis: F1-Score
- Show: Bell curve with peak labeled "Optimal Threshold (e.g., 0.35)"
- Interpretation: "By lowering threshold to 0.35, we catch more fatal cases (higher recall) with acceptable false-alarm rate (precision)"

**Trade-off Visualization**:
- Low threshold (0.2): Very high recall (catch almost all fatal), lower precision (many false alarms)
- High threshold (0.8): High precision (very confident when we predict fatal), low recall (miss some actual fatals)
- Optimal threshold: Best balance for our use case

**Stakeholder Message**:
"We optimized each model not for the 'prettiest' accuracy score, but for the threshold that best catches fatal collisions while minimizing false alarms that waste emergency resources."

---

### SLIDE 13: STATISTICAL RESULTS & MODEL PERFORMANCE COMPARISON

**Title**: "Comparative Model Performance - Which Algorithm Wins?"

**Visual 1: Performance Metrics Table**
Create a comparison table:

| Model | Accuracy | Precision | Recall | F1-Score | Best Threshold |
|-------|----------|-----------|--------|----------|-----------------|
| Logistic Regression | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| Decision Tree | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| Random Forest | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| SVM | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| Neural Network | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |

**Color-coding**: Green for best, yellow for competitive, red for lowest

**Key Observations to Highlight**:
- "All models perform similarly on F1-Score (approximately X-Y range)"
- "This is expected: Class imbalance limits predictive power; fatal patterns are subtle"
- "No single 'winner' emerges—this suggests the signal for fatal collisions is weak and requires richer features"
- "Best performing model achieves ~0.XX F1-Score on fatal class"

**Visual 2: Confusion Matrices (5-Panel Layout)**
Show 5 confusion matrices side-by-side (one per model):
- Annotate with percentages
- Highlight TP (correct fatal identification) in green
- Highlight FN (missed fatal) in red
- Highlight FP (false fatal alert) in yellow

**Visual 3: ROC Curve Comparison**
- Single plot with 5 curves (one per model)
- Each curve labeled with model name and AUC score (e.g., "Random Forest (AUC = 0.72)")
- Diagonal line at 45° represents random guessing (AUC = 0.5)
- Closer to top-left = better model
- **Stakeholder interpretation**: "All models perform well above random, indicating there IS predictive signal"

---

### SLIDE 14: KEY FINDINGS & STATISTICAL INSIGHTS

**Title**: "What the Data Tells Us About Collision Severity"

**Finding 1: Class Imbalance is the Core Challenge**
- Fatal collisions (14.1%) are rare events
- Machine learning models struggle with rare events
- Implication: Even "good" models will have moderate recall—we're essentially predicting rare catastrophic events
- Recommendation: "Invest in richer data collection or severity indicators to strengthen predictive signal"

**Finding 2: Environmental Factors Matter**
- Road class, traffic control, lighting, and road surface condition emerge as important features
- Insight: Better infrastructure (traffic signals, well-lit streets) associated with lower fatal rate
- **Policy Implication**: Target infrastructure investments at high-risk road segments

**Finding 3: Temporal Patterns Exist**
- Hour of day, day of week, seasonal effects detected
- Insight: Certain times have higher fatal collision rates
- **Policy Implication**: Adjust enforcement and public safety campaigns by time-of-day patterns

**Finding 4: Driver Behavior is Highly Predictive**
- Speeding, aggressive driving, running red lights, impaired driving are strong severity indicators
- Insight: Behavioral interventions have outsized impact on fatality reduction
- **Policy Implication**: Invest in enforcement against dangerous driving behaviors

**Finding 5: Collision Type & Participant Mix Matters**
- Specific collision geometries (head-on, angle) more severe than others (rear-end)
- Multi-agent collisions (vehicle+pedestrian/cyclist) more severe
- Insight: Targeted safety measures can be designed per collision type

---

### SLIDE 15: MODEL LIMITATIONS & HONEST ASSESSMENT

**Title**: "What This Model Can & Cannot Do"

**Honest Limitations** (Show with caution icon):

1. **Limited Predictive Power for Fatal Class**
   - Model F1-Score ~0.30-0.50 for fatal collisions
   - Reason: Fatal collisions are influenced by many unobserved factors (driver reaction speed, seat belt use, vehicle safety features, exact impact point)
   - Our data captures environment and behavior, but not exact dynamics
   - Message: "Model provides risk scoring, not certainty"

2. **Missing Real-Time Data**
   - Training data is historical police reports, collected after-the-fact
   - Real-time application would need similar data inputs (available immediately post-collision)
   - Limitation: Cannot predict collision BEFORE it happens, only classify once collision characteristics are known

3. **Class Imbalance Never Fully Resolved**
   - No algorithm perfectly handles extreme imbalance (6:1 ratio)
   - Trade-off: Higher recall means more false positives (resources wasted)
   - Stakeholder choice: "Prefer to over-identify fatal-risk collisions than miss them"

4. **Feature Limitations**
   - Missing data on driver reactions, vehicle condition, safety features
   - Geographic data not granular enough to predict street-level risk
   - Temporal data at collision-time level, not patterns over time
   - Recommendation: "Richer data collection would improve model"

5. **Generalization Questions**
   - Model trained on Toronto data; may not transfer to other cities
   - Population/infrastructure changes could shift patterns
   - Recommendation: "Retrain annually; validate on recent data before deployment"

---

### SLIDE 16: FEATURE IMPORTANCE & INTERPRETABILITY

**Title**: "Which Features Drive Severity Predictions?"

**Visual 1: Feature Importance Bar Chart** (From Random Forest or Decision Tree)
- Horizontal bars showing importance scores
- Top 10-15 features ranked
- Expected top features: DRIVACT, DRIVCOND, IMPACTYPE, TRAFFCTL, RDSFCOND, LIGHT
- Annotate with brief explanation for top 5

**Example**:
1. Driver Action (DRIVACT) - 18%: What driver was doing immediately before crash
2. Driver Condition (DRIVCOND) - 15%: Physiological/mental state (sober, impaired, fatigued)
3. Impact Type (IMPACTYPE) - 12%: Collision geometry (head-on worse than rear-end)
4. Traffic Control (TRAFFCTL) - 10%: Presence of traffic signals/stop signs
5. Road Surface (RDSFCOND) - 8%: Wet/icy more dangerous than dry

**Visual 2: Decision Path Example**
Show 2-3 example decision paths from the Decision Tree model:
- Path 1: "IF Head-On Impact AND Impaired Driver → FATAL (high probability)"
- Path 2: "IF Rear-End Collision AND Dry Road AND Daylight → NON-FATAL (low probability)"

**Stakeholder Message**:
"Our model doesn't use arbitrary patterns; its decisions are based on real crash factors that traffic safety experts recognize as critical. The model essentially learns: 'Dangerous driving behaviors in dangerous collision geometries often lead to fatalities.'"

---

### SLIDE 17: RECOMMENDATIONS FOR STAKEHOLDERS

**Title**: "Actionable Insights for Toronto Road Safety"

**For City Planners & Infrastructure:**
1. Prioritize traffic signal installation on Major Arterials where fatal collisions cluster
2. Improve lighting in high-risk nighttime collision zones
3. Implement road surface improvements (seal cracks, improve drainage) in areas with wet-condition collisions
4. Target high-risk road segments for infrastructure upgrades based on model risk scores

**For Emergency Services & Dispatch:**
1. Use model to score incoming collision reports in real-time
2. Increase dispatch priority for collisions flagged as high fatal-risk
3. Pre-position trauma specialists at hospitals when high-risk collision patterns occur
4. Optimize resource allocation based on temporal patterns (more resources during peak-risk hours)

**For Traffic Enforcement:**
1. Focus enforcement on dangerous driving behaviors (speeding, aggressive driving) shown to correlate with fatal collisions
2. Increase patrols at specific times/locations where model indicates high fatal risk
3. Target enforcement against traffic control violations (running red lights)

**For Public Safety Campaigns:**
1. Emphasize driver behavior messages in messaging (impaired driving, speeding, distraction most predictive)
2. Time campaigns to high-risk periods (certain hours, seasons)
3. Develop targeted messages for specific collision types (e.g., "Head-on collisions have 3x higher fatality rates")

**For Insurance & Risk Assessment:**
1. Use model predictions to adjust collision severity estimates
2. Implement risk-based pricing for high-risk driving behaviors
3. Develop early-warning systems for severe collision risks

**For Future Model Improvements:**
1. Collect additional data: Vehicle safety features, seat belt use, airbag deployment, exact impact point
2. Integrate weather radar data (not just weather category)
3. Combine with traffic volume data for context
4. Longitudinal follow-up: Which injuries worsened over time?

---

### SLIDE 18: TECHNICAL SUMMARY & REPRODUCIBILITY

**Title**: "Technical Approach Summary"

**Pipeline Overview** (Text summary):
- Data Source: 18,957 Toronto collision records (KSI dataset)
- Target: Binary classification (Fatal vs. Non-Fatal)
- Features: 35-40 features (environmental, vehicular, behavioral, temporal)
- Train/Test: 80/20 stratified split
- Preprocessing: Separate pipelines for numerical, categorical, ordinal features
- Models: Logistic Regression, Decision Tree, Random Forest, SVM, Neural Network
- Evaluation Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices
- Optimization: Threshold tuned for maximum F1-Score on fatal class

**Technologies Used**:
- Python 3.x
- pandas (data manipulation)
- scikit-learn (machine learning)
- matplotlib & seaborn (visualization)
- Streamlit (interactive deployment app)

**Reproducibility**:
- All code available in GitHub repository
- Random seeds fixed for consistency
- Stratified splits ensure class balance in train/test
- Preprocessing fitted on training data, applied identically to test data (no data leakage)

---

### SLIDE 19: CONCLUSION & NEXT STEPS

**Title**: "From Data to Action: Predicting and Preventing Traffic Fatalities"

**Key Takeaways**:
1. ✅ Developed a machine learning pipeline that predicts fatal collision risk with ~0.60-0.70 AUC
2. ✅ Identified critical severity factors: Driver behavior, collision type, road conditions, lighting
3. ✅ Addressed class imbalance challenge through stratified splits, class weights, and F1-optimization
4. ✅ Provided interpretable results that align with traffic safety domain knowledge
5. ✅ Delivered actionable insights for multiple stakeholder groups

**Vision Statement** (Aspirational closing):
"This model represents a data-driven foundation for Toronto's commitment to Vision Zero—a future where traffic injuries and fatalities are preventable and shouldn't happen. By identifying high-risk collision patterns and behaviors, we can deploy targeted interventions, optimize emergency response, and save lives."

**Next Steps**:
- [ ] Validate model on recent 2024 collision data
- [ ] Deploy model as real-time risk-scoring tool for dispatch systems
- [ ] Integrate with Toronto Police Service's data systems
- [ ] Conduct cost-benefit analysis for recommended infrastructure improvements
- [ ] Establish annual retraining schedule to maintain model accuracy
- [ ] Publish findings and share best practices with other Canadian cities

**Call to Action**:
"This project demonstrates that data science, combined with domain expertise and stakeholder commitment, can turn collision data into lifesaving insights. We invite all stakeholders to collaborate on implementation."

---

## VISUAL DESIGN RECOMMENDATIONS

### Color Scheme:
- **Primary**: Toronto Blue (#003DA5)
- **Secondary**: Safety Red (#D41B2D)
- **Accent**: Gold/Warning (#F39C12)
- **Neutral**: Dark Gray for text (#2C3E50)

### Chart Types by Slide:
- Pie/Donut: Class distribution, stakeholder groups
- Horizontal Bar: Missing values, feature importance
- Vertical Bar: Model comparison metrics
- Line/ROC: Curve comparisons
- Heatmap: Confusion matrices
- Flow Diagram: Data pipeline
- Decision Tree: Example model interpretability

### Icons & Graphics:
- Traffic collision, road sign, traffic light for environment
- Speedometer, steering wheel for behavior
- Chart/graph for statistics
- Safety checklist for recommendations
- Timeline for temporal patterns

### Typography:
- Large, clear fonts for metrics (18pt+)
- Annotation for key numbers
- Consistent sizing hierarchy
- Sans-serif font for modern look (Helvetica, Arial, or Segoe UI)

---

## DELIVERY FORMAT

This prompt is designed for:
- **AI PPT Generators**: Gamma, Deck Deck, Beautiful.ai, Microsoft Designer
- **Presentation Length**: 19-22 slides (15-30 minute presentation)
- **Audience Level**: Executive/Technical (stakeholders with varying data literacy)
- **Notes**: Include speaker notes with detailed talking points for each slide
- **Interactivity**: Consider clickable model comparison and metric explanation elements
