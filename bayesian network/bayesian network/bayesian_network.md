```python
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import HillClimbSearch, BIC  

from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
```


```python
df = pd.read_csv('city_lifestyle_dataset.csv')

df.shape
```




    (300, 10)




```python
df.columns
```




    Index(['city_name', 'country', 'population_density', 'avg_income',
           'internet_penetration', 'avg_rent', 'air_quality_index',
           'public_transport_score', 'happiness_score', 'green_space_ratio'],
          dtype='object')




```python
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>city_name</th>
      <th>country</th>
      <th>population_density</th>
      <th>avg_income</th>
      <th>internet_penetration</th>
      <th>avg_rent</th>
      <th>air_quality_index</th>
      <th>public_transport_score</th>
      <th>happiness_score</th>
      <th>green_space_ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Old Vista</td>
      <td>Europe</td>
      <td>2775</td>
      <td>3850</td>
      <td>86.4</td>
      <td>1310</td>
      <td>43</td>
      <td>52.0</td>
      <td>8.5</td>
      <td>23.8</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Beachport</td>
      <td>Europe</td>
      <td>3861</td>
      <td>3700</td>
      <td>78.1</td>
      <td>1330</td>
      <td>42</td>
      <td>62.8</td>
      <td>8.1</td>
      <td>33.1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Valleyborough</td>
      <td>Europe</td>
      <td>2562</td>
      <td>4310</td>
      <td>80.1</td>
      <td>1330</td>
      <td>39</td>
      <td>73.2</td>
      <td>8.5</td>
      <td>40.2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>City</td>
      <td>Europe</td>
      <td>3192</td>
      <td>3970</td>
      <td>81.2</td>
      <td>1480</td>
      <td>60</td>
      <td>49.2</td>
      <td>8.5</td>
      <td>43.6</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Falls</td>
      <td>Europe</td>
      <td>3496</td>
      <td>4320</td>
      <td>100.0</td>
      <td>1510</td>
      <td>64</td>
      <td>93.7</td>
      <td>8.5</td>
      <td>42.5</td>
    </tr>
  </tbody>
</table>
</div>




```python
def discretize_column(series):
    return pd.qcut(series, q=3, labels=['Low', 'Medium', 'High'], duplicates='drop')
```


```python
selected_columns = [
    'avg_income', 'population_density', 'avg_rent', 
    'air_quality_index', 'green_space_ratio', 
    'public_transport_score', 'happiness_score'
]
df_subset = df[selected_columns].copy()

df_discrete = df_subset.apply(discretize_column)

print("Унікальні значення після дискретизації:")
for col in df_discrete.columns:
    print(f"{col}: {df_discrete[col].unique().tolist()}")
    
df_discrete.head()
```

    Унікальні значення після дискретизації:
    avg_income: ['High', 'Medium', 'Low']
    population_density: ['Medium', 'Low', 'High']
    avg_rent: ['High', 'Medium', 'Low']
    air_quality_index: ['Low', 'Medium', 'High']
    green_space_ratio: ['Low', 'Medium', 'High']
    public_transport_score: ['Medium', 'High', 'Low']
    happiness_score: ['High', 'Medium', 'Low']





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>avg_income</th>
      <th>population_density</th>
      <th>avg_rent</th>
      <th>air_quality_index</th>
      <th>green_space_ratio</th>
      <th>public_transport_score</th>
      <th>happiness_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>High</td>
      <td>Medium</td>
      <td>High</td>
      <td>Low</td>
      <td>Low</td>
      <td>Medium</td>
      <td>High</td>
    </tr>
    <tr>
      <th>1</th>
      <td>High</td>
      <td>Medium</td>
      <td>High</td>
      <td>Low</td>
      <td>Medium</td>
      <td>High</td>
      <td>High</td>
    </tr>
    <tr>
      <th>2</th>
      <td>High</td>
      <td>Medium</td>
      <td>High</td>
      <td>Low</td>
      <td>High</td>
      <td>High</td>
      <td>High</td>
    </tr>
    <tr>
      <th>3</th>
      <td>High</td>
      <td>Medium</td>
      <td>High</td>
      <td>Medium</td>
      <td>High</td>
      <td>Low</td>
      <td>High</td>
    </tr>
    <tr>
      <th>4</th>
      <td>High</td>
      <td>Medium</td>
      <td>High</td>
      <td>Medium</td>
      <td>High</td>
      <td>High</td>
      <td>High</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Будуємо ручну структуру на основі логічних припущень:
# 1. Дохід (avg_income) впливає на оренду (avg_rent)
# 2. Густота населення (population_density) впливає на якість повітря (air_quality_index) та транспорт (public_transport_score)
# 3. Зелені зони (green_space_ratio) впливають на якість повітря (air_quality_index)
# 4. Дохід та зелені зони впливають на загальний рівень щастя (happiness_score)

manual_edges = [
    ('avg_income', 'avg_rent'),
    ('population_density', 'air_quality_index'),
    ('population_density', 'public_transport_score'),
    ('green_space_ratio', 'air_quality_index'),
    ('avg_income', 'happiness_score'),
    ('green_space_ratio', 'happiness_score')
]

# Використовуємо новий клас DiscreteBayesianNetwork
manual_model = DiscreteBayesianNetwork(manual_edges)

print("Вузли ручної моделі:", manual_model.nodes())
print("Ребра ручної моделі:", manual_model.edges())
```

    Вузли ручної моделі: ['avg_income', 'avg_rent', 'population_density', 'air_quality_index', 'public_transport_score', 'green_space_ratio', 'happiness_score']
    Ребра ручної моделі: [('avg_income', 'avg_rent'), ('avg_income', 'happiness_score'), ('population_density', 'air_quality_index'), ('population_density', 'public_transport_score'), ('green_space_ratio', 'air_quality_index'), ('green_space_ratio', 'happiness_score')]



```python
# Ініціалізуємо алгоритм пошуку
hc_search = HillClimbSearch(df_discrete)

# Знаходимо найкращу структуру з використанням BIC
best_model_structure = hc_search.estimate(scoring_method=BIC(df_discrete))

# Створюємо модель на основі знайденої структури (оновлений клас)
auto_model = DiscreteBayesianNetwork(best_model_structure.edges())

print("Ребра автоматично знайденої моделі:")
print(auto_model.edges())
```

    /var/folders/nb/b17n0p5x2_v0xw_0lht3d53m0000gp/T/ipykernel_7904/2848201021.py:2: FutureWarning: HillClimbSearch is deprecated and will be removed in v1.3.0. Please use
                pgmpy.causal_discovery.HillClimbSearch instead.
      hc_search = HillClimbSearch(df_discrete)



      0%|          | 0/1000000 [00:00<?, ?it/s]


    Ребра автоматично знайденої моделі:
    [('avg_income', 'happiness_score'), ('avg_income', 'public_transport_score'), ('happiness_score', 'air_quality_index'), ('public_transport_score', 'population_density'), ('population_density', 'green_space_ratio'), ('avg_rent', 'avg_income'), ('air_quality_index', 'population_density')]



```python
import matplotlib.pyplot as plt
import networkx as nx

fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Візуалізація ручної моделі
nx.draw_circular(
    manual_model, 
    with_labels=True, 
    node_size=3000, 
    node_color="skyblue", 
    font_size=10, 
    font_weight="bold", 
    arrowsize=20, 
    ax=ax[0]
)
ax[0].set_title("Ручна структура (Експертна)", fontsize=14)

# Візуалізація автоматичної моделі
nx.draw_circular(
    auto_model, 
    with_labels=True, 
    node_size=3000, 
    node_color="lightgreen", 
    font_size=10, 
    font_weight="bold", 
    arrowsize=20, 
    ax=ax[1]
)
ax[1].set_title("Автоматична структура (Hill Climb + BIC)", fontsize=14)

plt.tight_layout()
plt.show()
```


    
![png](bayesian%20network/bayesian_network_files/bayesian%20network/bayesian_network_8_0.png)
    



```python
# Навчання параметрів (CPTs) на дискретизованих даних
# Просто викликаємо fit() - у новій версії MLE використовується за замовчуванням
auto_model.fit(df_discrete)

# Перевірка моделі на коректність (сума ймовірностей = 1 тощо)
assert auto_model.check_model() == True
print("Параметри успішно навчені. Модель коректна!\n")

# Виведемо таблицю ймовірностей для цільової змінної (happiness_score)
print("CPT для вузла 'happiness_score':")
try:
    print(auto_model.get_cpds('happiness_score'))
except Exception as e:
    print(f"Не вдалося вивести CPT для happiness_score: {e}")
```

    Параметри успішно навчені. Модель коректна!
    
    CPT для вузла 'happiness_score':
    +-------------------------+-----+--------------------+
    | avg_income              | ... | avg_income(Medium) |
    +-------------------------+-----+--------------------+
    | happiness_score(High)   | ... | 0.14               |
    +-------------------------+-----+--------------------+
    | happiness_score(Low)    | ... | 0.25               |
    +-------------------------+-----+--------------------+
    | happiness_score(Medium) | ... | 0.61               |
    +-------------------------+-----+--------------------+



```python
from pgmpy.inference import VariableElimination

# Ініціалізуємо об'єкт для інференції
infer = VariableElimination(auto_model)

print("--- СЦЕНАРІЙ 1: Прогнозуючий (Причина -> Наслідок) ---")
# Як високий дохід впливає на ймовірність щастя?
try:
    q1 = infer.query(variables=['happiness_score'], evidence={'avg_income': 'High'})
    print(q1)
except Exception as e:
    print(f"Помилка інференції (сценарій 1): {e}")
print("\n")

print("--- СЦЕНАРІЙ 2: Діагностичний (Наслідок -> Причина) ---")
# Якщо ми знаємо, що щастя 'Low', яка ймовірність того, що зелені зони 'Low'?
try:
    q2 = infer.query(variables=['green_space_ratio'], evidence={'happiness_score': 'Low'})
    print(q2)
except Exception as e:
    print(f"Помилка інференції (сценарій 2): {e}")
print("\n")

print("--- СЦЕНАРІЙ 3: Аналіз впливу кількох змінних (Explaining away) ---")
# Як одночасний низький дохід та низька кількість зелених зон впливають на щастя?
try:
    q3 = infer.query(
        variables=['happiness_score'], 
        evidence={'avg_income': 'Low', 'green_space_ratio': 'Low'}
    )
    print(q3)
except Exception as e:
     print(f"Помилка інференції (сценарій 3): {e}")
```

    --- СЦЕНАРІЙ 1: Прогнозуючий (Причина -> Наслідок) ---
    +-------------------------+------------------------+
    | happiness_score         |   phi(happiness_score) |
    +=========================+========================+
    | happiness_score(High)   |                 0.8600 |
    +-------------------------+------------------------+
    | happiness_score(Low)    |                 0.0100 |
    +-------------------------+------------------------+
    | happiness_score(Medium) |                 0.1300 |
    +-------------------------+------------------------+
    
    
    --- СЦЕНАРІЙ 2: Діагностичний (Наслідок -> Причина) ---
    +---------------------------+--------------------------+
    | green_space_ratio         |   phi(green_space_ratio) |
    +===========================+==========================+
    | green_space_ratio(High)   |                   0.2893 |
    +---------------------------+--------------------------+
    | green_space_ratio(Low)    |                   0.3891 |
    +---------------------------+--------------------------+
    | green_space_ratio(Medium) |                   0.3216 |
    +---------------------------+--------------------------+
    
    
    --- СЦЕНАРІЙ 3: Аналіз впливу кількох змінних (Explaining away) ---
    +-------------------------+------------------------+
    | happiness_score         |   phi(happiness_score) |
    +=========================+========================+
    | happiness_score(High)   |                 0.0000 |
    +-------------------------+------------------------+
    | happiness_score(Low)    |                 0.8073 |
    +-------------------------+------------------------+
    | happiness_score(Medium) |                 0.1927 |
    +-------------------------+------------------------+

