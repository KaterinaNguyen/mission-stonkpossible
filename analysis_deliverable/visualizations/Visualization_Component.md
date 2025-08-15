## Visualization Component

### Visualization 1: Summary of Hypothesis Test Results
![Summary of Hypothesis Test Results](hypothesis_tests_summary_bar_plot.png) 

* Generated from code in make_visualizations.py

**Why this representation?:**
This annotated bar plot combines visual and statistical info in one concise chart. Specifically, it displays the test statistic magnitude, p-values, and significance indicators. We used this representation because it is clean and directly maps to each hypothesis, providing a clear overview of the results from hypothesis testing.

**Alternative representations:**
Some alternative representations include a combination of a table and bar plot, or even a text summary with confidence interval plots.

**Challenges:**
We had difficulties doing text alignment, since there is a lot of information to be communicated via this one chart. Specifically, we had the most alignment issues in compact bars or small spaces within the chart.

**Standalone or context required?:**
Our visualization can be understood standalone. The p-values and significance are labeled directly on the chart, with clear visual hierarchy. 


### Visualization 2: Box Plot for Hypothesis 1: Reddit Volume vs. Stock Volatility
![Box Plot for Hypothesis 1](hypothesis1_boxplot.png) 

* Generated from code in make_visualizations.py

**Why this representation?:**
This box plot is able to effectively communicate distributions, medians, and outliers in one concise plot. We used this representation because it is able to show the spread and skew of stock volatility under different Reddit volume groups, highlighting how volume of posts on Reddit can relate to stock volatility.

**Alternative representations:**
We considered using density plots to visualize distribution shape, but the box plot offered a clearer summary in the context of the result of hypothesis testing. 

**Challenges:**
We had difficulties binning continuous Reddit volume into "High" and "Low" volume groups, since this choice would inevitably introduce some subjectivity. Additionally, visual outliers as displayed in the plot might distract from the general trend, even though it provides more information.

**Standalone or context required?:**
Our visualization can be understood standalone. The axis labels and title make the grouping and hypothesis context very clear.


### Visualization 3: Radar Plot of Cluster Characteristics (based on K-Means Clustering)
![Radar Plot of Cluster Characteristics](radar_plot_clusters.png) 

* Generated from code in make_visualizations.py

**Why this representation?:**
This radar plot helps us to visualize how different clusters score across multiple relevant features (sentiment, volume, next day return, volatility, mentions, engagement). Therefore, it is able to provide a compact and intuitive comparison of multi-dimensional cluster profiles and highlight key differences in behavior patterns in a concise plot.

**Alternative representations:**
We considered using heatmaps of cluster centroids or parallel coordinates plots as alternative representations to visualize the clustering.

**Challenges:**
Radar plots require normalization of data across features, which will inevitably obscure true scale differences between features, so this was definitely a challenge and limitation that we had. Furthermore, interpreting the radial layout can be unintuitive for some viewers.

**Standalone or context required?:**
Our visualization requires context to be fully understood. Normalized values and radial scales are not completely self-explanatory without knowing that 0.0-1.0 represents relative comparisons within each feature. 


### Visualization 4: Accuracy and F1 Score by Ticker (based on KNN)
![Accuracy and F1 Score by Ticker](ticker_performance_comparison.png) 

* Generated from code in knn.py

**Why this representation?:**
These bar plots offer a straightforward way to compare classification performance metrics (i.e. accuracy and F1 score) across different stock tickers. This format of visualization therefore made it easy to identify which tickers the model performed well on.

**Alternative representations:**
We considered using grouped or stacked bar plots as a more compact alternative, showing both metrics side-by-side. Also, a line plot could be used if tracking model performance over time.

**Challenges:**
Presenting both accuracy and F1 score comparisons across the different stock tickers without crowding the visual space required two subplots, which slightly separates the comparison and can be less ideal for some viewers.

**Standalone or context required?:**
Our visualization can be understood partially standalone. The chart is definitely clearly readable on its own, but it would be helpful to have an additional caption on a separate document explaining the model or classification task more clearly. 


### Visualization 5: 3D Scatter Plot with Clustered Sentiment, Mentions, and Next-Day Return (based on K-Means Clustering)
![3D Scatter Plot with Clustered Sentiment, Mentions, and Next-Day Return](3d_clusters.png) 

* Generated from code in kmeans.py

**Why this representation?:**
The 3D scatter plot offers a concise visualization of how clusters separate in three key features: sentiment, number of mentions, and next-day return. The use of depth adds dimension to the cluster separation and reveals hidden patterns that 2D plots might miss.

**Alternative representations:**
We considered using pairwise 2D scatter plots which could also show cluster separability, although less dynamically. 

**Challenges:**
The main challenge in visualizing the results was definitely the visual clutter and overlap in the 3D space. It is definitely harader to interpret depth without interactive rotation.

**Standalone or context required?:**
Our visualization can be understood partially standalone. While the axis labels provide a pretty clear interpretation of the 3D scaatter plot, the interpretation can be made stronger when accompanied by a short description of what clustering method and features were used. 