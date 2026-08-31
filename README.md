# Market Basket Analysis

## Project Overview

Market Basket Analysis is a data analytics technique used to identify relationships and purchasing patterns between products in transaction data.

This project applies **Association Rule Mining** to discover products that are frequently purchased together and generate useful business recommendations.

The project includes data preprocessing, exploratory data analysis, frequent itemset generation, association rule mining, visualization, and an interactive Streamlit dashboard.

---

## Objectives

* Analyze customer purchasing patterns
* Identify frequently purchased product combinations
* Generate association rules using Apriori
* Calculate Support, Confidence, and Lift
* Identify strong product associations
* Provide product recommendations
* Present the analysis through an interactive Streamlit dashboard

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* MLxtend
* Streamlit
* Jupyter Notebook
* Git & GitHub

---

## Methodology

The project follows these major steps:

```text
Transaction Dataset
        ↓
Data Cleaning
        ↓
Data Preprocessing
        ↓
Exploratory Data Analysis
        ↓
Transaction / Basket Formation
        ↓
Frequent Itemset Generation
        ↓
Apriori Algorithm
        ↓
Association Rule Mining
        ↓
Support / Confidence / Lift
        ↓
Product Recommendations
        ↓
Streamlit Dashboard
```

---

## Association Rule Mining

The Apriori algorithm is used to identify frequent itemsets and generate association rules.

### Support

Support measures how frequently an itemset appears in the transactions.

```text
Support(A) =
Number of transactions containing A
------------------------------------
Total number of transactions
```

### Confidence

Confidence measures how often item B is purchased when item A is purchased.

```text
Confidence(A → B) =
Support(A ∪ B)
----------------
Support(A)
```

### Lift

Lift measures how strongly two products are associated compared with random occurrence.

```text
Lift(A → B) =
Confidence(A → B)
------------------
Support(B)
```

A lift value greater than 1 generally indicates a positive association between the products.

---

## Project Features

### Dashboard

The interactive dashboard provides an overview of the market basket analysis results.

### Product Analysis

Users can explore frequently purchased products and product combinations.

### Association Rules

The application displays generated rules along with:

* Support
* Confidence
* Lift

### Recommendations

The application can provide product recommendations based on discovered purchasing patterns.

### Visualizations

The project includes charts to make product relationships and purchasing patterns easier to understand.

---

## Project Structure

```text
market-basket-analysis/
│
├── app.py
├── market_basket_analysis.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── dataset.csv
│
└── outputs/
    ├── association_rules.csv
    └── charts/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/market-basket-analysis.git
```

Move into the project directory:

```bash
cd market-basket-analysis
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Run the Streamlit Application

Run:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Streamlit Application

**Live Demo:**
https://market-basket-analysis-vallideivanai.streamlit.app/

---

## Results

The project identifies meaningful relationships between products using association rule mining.

The generated rules help understand:

* Frequently purchased products
* Product combinations
* Strong product associations
* Potential cross-selling opportunities
* Product recommendation opportunities

---

## Business Applications

Market Basket Analysis can be used by businesses for:

* Product recommendations
* Cross-selling
* Store layout optimization
* Promotional offers
* Bundle creation
* Inventory planning
* Personalized marketing

---

## Future Enhancements

* Add real-time recommendation functionality
* Improve recommendation ranking
* Add interactive product filtering
* Integrate a larger transaction dataset
* Add customer segmentation
* Deploy the application for public access

---

## Developer

**Valli Deivanai**

B.Tech Information Technology Student
Aspiring AI & Full Stack Developer

### Connect With Me

* GitHub: https://github.com/vallideivanai-hub
* LinkedIn: https://www.linkedin.com/in/vallideivanai
* Email: [vallideivanai0603@gmail.com](mailto:vallideivanai0603@gmail.com)

---

## License

This project is created for educational and portfolio purposes.
