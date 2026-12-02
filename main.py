import pandas as pd
import numpy as np
import os
import time

#task 1 + 2
def task_1_2():
    #task 1
    df_base = pd.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
        'age': [25, 30, 35, 28, 42],
        'salary': [50000.0, 60000.0, 75000.0, 52000.0, 90000.0],
        'department': ['IT', 'HR', 'IT', 'Finance', 'HR'],
        'hiredate': pd.to_datetime(['2020-01-15', '2019-03-10', '2021-07-01', '2018-11-20', '2015-05-05']),
        'is_active': [True, True, False, True, True]
    })

    print(f"\n1\n")
    print(df_base)

    #task 2
    print(f"\n2\n")

    #sub-task 2.1
    file_with_index = 'data_with_index.csv'
    file_no_index = 'data_no_index.csv'
    df_base.to_csv(file_with_index)
    df_base.to_csv(file_no_index, index=False)

    #sub-task 2.2
    df_read = pd.read_csv(file_no_index)
    print(f"\n{df_read.dtypes}\n")

    #sub-task 2.3
    size_with = os.path.getsize(file_with_index)
    size_without = os.path.getsize(file_no_index)

    print(f"\nРазмер с индексом: {size_with}\n")
    print(f"Размер без индекса: {size_without}\n")
    print(f"Экономия: {size_with - size_without}\n")

    #sub-task 2.4
    df_fast = pd.read_csv(
        file_no_index,
        usecols=['id', 'name', 'salary', 'hiredate'], # Читаем только 4 колонки из 7
        dtype={'id': 'int32', 'name': 'string', 'salary': 'float32'}, # Указываем типы
        parse_dates=['hiredate'] # Сразу превращаем в datetime
    )

    print(f"Типы данных после оптимизированного чтения:")
    print(df_fast.dtypes)
    print(f"\nПервые строки:")
    print(df_fast.head(5))

#task 3
def task_3():
    print(f"\n3\n")

    #sub-task 3.1
    data = {
        'id': [1, 2, 3],
        'name': ['Alice', 'Bob', 'Charlie'],
        'department': ['IT', 'HR', 'IT'],
        'skills': [
            ['Python', 'SQL', 'Pandas'],
            ['Recruiting', 'Communication'],
            ['Java', 'Spring', 'SQL']
        ]
    }

    df_json = pd.DataFrame(data)

    print(df_json)
    print(f"\n")

    #sub-task 3.2
    orientations = ['records', 'columns', 'index', 'split']
    file_names = {}

    for orient in orientations:
        filename = f'data_{orient}.json'
        file_names[orient] = filename
        df_json.to_json(filename, orient=orient, force_ascii=False, indent=2)
        print(f"Файл: {filename}")

    #sub-task 3.3
    for orient, filename in file_names.items():
        size = os.path.getsize(filename)
        print(f"Ориентация '{orient}': {size}")

    print("\norient='records':")
    with open('data_records.json', 'r', encoding='utf-8') as f:
        print(f.read()[:200] + "...") 

    print("\nПorient='split':")
    with open('data_split.json', 'r', encoding='utf-8') as f:
        print(f.read()[:300] + "...") 

    #sub-task 3.4
    df_read_json = pd.read_json('data_records.json', orient='records')
    df_exploded = df_read_json.explode('skills')

    df_normalized = pd.json_normalize(
        df_read_json.to_dict('records'), 
        meta=['id', 'name', 'department'], 
        record_path='skills',
        record_prefix='skill_'
    )

    print(f"\nРезультат explode:")
    print(df_exploded)

    print(f"\nРезультат json_normalize:")
    print(df_normalized)

#task 4
def task_4():
    print(f"\n4\n")

    #sub-task 4.1
    np.random.seed(42)
    n_rows = 1_000_000 

    df_main = pd.DataFrame({
        'id': np.arange(n_rows),
        'name': np.random.choice(['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'], n_rows),
        'salary': np.random.uniform(30000, 150000, n_rows).round(2),
        'department': np.random.choice(['IT', 'HR', 'Finance', 'Sales'], n_rows),
        'hiredate': pd.date_range(start='2010-01-01', periods=n_rows, freq='min'),
        'is_active': np.random.choice([True, False], n_rows)
    })


    df_main.to_csv('main_data.csv', index=False)
    print("CSV файл создан.")

    algorithms = ['snappy', 'gzip', 'brotli']
    parquet_files = {}

    for algo in algorithms:
        filename = f'main_data_{algo}.parquet'
        parquet_files[algo] = filename
        df_main.to_parquet(filename, compression=algo, index=False)
        print(f"\nСохранен: {filename}")

    #sub-task 4.2
    csv_size = os.path.getsize('main_data.csv')
    print(f"CSV: {csv_size / (1024*1024):.2f} MB")

    for algo, filename in parquet_files.items():
        size = os.path.getsize(filename)
        ratio = (size / csv_size) * 100
        print(f"Parquet ({algo}): {size / (1024*1024):.2f} MB ({ratio:.1f}% от CSV)")


    #sub-task 4.3
    start = time.time()
    df_csv = pd.read_csv('main_data.csv', parse_dates=['hiredate'])
    time_csv = time.time() - start
    print(f"\nВремя чтения CSV: {time_csv:.4f}")

    start = time.time()
    df_parquet = pd.read_parquet('main_data_snappy.parquet')
    time_parquet = time.time() - start
    print(f"Время чтения Parquet (snappy): {time_parquet:.4f}")
    print(f"Parquet быстрее в {time_csv / time_parquet:.1f}")

    #sub-task 4.4
    columns_to_read = ['id', 'salary']

    start = time.time()
    df_pruned = pd.read_parquet('main_data_snappy.parquet', columns=columns_to_read)
    time_pruned = time.time() - start
    print(f"\nВремя чтения 2-х колонок из Parquet: {time_pruned:.4f}")
    print(f"Ускорение по сравнению с полным чтением Parquet: {time_parquet / time_pruned:.1f} ")

    start = time.time()
    df_csv_pruned = pd.read_csv('main_data.csv', usecols=columns_to_read)
    time_csv_pruned = time.time() - start
    print(f"Время чтения 2-х колонок из CSV (с usecols): {time_csv_pruned:.4f}")

    #sub-task 4.5
    print("\nТипы в исходном DataFrame:")
    print(df_main.dtypes)
    print("\nТипы после чтения из Parquet:")
    print(df_parquet.dtypes)

    types_match = df_main.dtypes.equals(df_parquet.dtypes)
    print(f"\nТипы данных полностью совпадают: {types_match}")

#task 5
def task_5():
    print(f"\n5\n")

    #sub-task 5.1
    np.random.seed(42)
    df = pd.DataFrame({
        'id': np.arange(10000),
        'name': np.random.choice(['Alice', 'Bob', 'Charlie'], 10000),
        'department': np.random.choice(['IT', 'HR', 'Finance'], 10000),
        'salary': np.random.uniform(30000, 150000, 10000).round(2)
    })

    df_agg = df.groupby('department')['salary'].mean().reset_index()
    df_agg.columns = ['department', 'avg_salary']

    df.to_csv('data_for_hdf.csv', index=False)

    hdf_filename = 'data_store.h5'

    with pd.HDFStore(hdf_filename, mode='w') as store:
        store.put('main_data', df, format='table', data_columns=['department', 'salary'])
        store.put('aggregated_data', df_agg, format='table')

    print(f"Данные сохранены в {hdf_filename} под ключами 'main_data' и 'aggregated_data'")

    #sub-task 5.2
    df_agg_read = pd.read_hdf(hdf_filename, key='aggregated_data')
    print(f"\nПрочитан объект 'aggregated_data':")
    print(df_agg_read)


    #sub-task 5.3
    with pd.HDFStore('data_fixed.h5', mode='w') as store:
        store.put('main_data_fixed', df, format='fixed')

    #sub-task 5.4
    start = time.time()
    df_filtered = pd.read_hdf(
        hdf_filename, 
        key='main_data', 
        where='department == "IT" and salary > 100000'
    )
    time_query = time.time() - start

    print(f"\nНайдено строк по запросу: {len(df_filtered)}")
    print(f"\nВремя выполнения запроса: {time_query:.4f} сек")
    print(f"\nПервые 3 строки результата:")
    print(df_filtered.head(3))

    try:
        pd.read_hdf('data_fixed.h5', key='main_data_fixed', where='department == "IT"')
    except Exception as e:
        print(f"\nОшибка при попытке запроса к формату 'fixed':\n{e}")


    #sub-task 5.5
    csv_size = os.path.getsize('data_for_hdf.csv')
    hdf_size_table = os.path.getsize(hdf_filename)
    hdf_size_fixed = os.path.getsize('data_fixed.h5')

    print(f"\nРазмер CSV: {csv_size / 1024:.2f} KB")
    print(f"Размер HDF5 (table): {hdf_size_table / 1024:.2f} KB")
    print(f"Размер HDF5 (fixed): {hdf_size_fixed / 1024:.2f} KB")

#task 6
def task_6():
    print(f"\n6\n")

    #sub-task 6.1
    np.random.seed(42)
    n_rows = 1_000_000
    df_big = pd.DataFrame({
        'id': np.arange(n_rows),
        'name': np.random.choice(['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'], n_rows),
        'salary': np.random.uniform(30000, 150000, n_rows).round(2),
        'department': np.random.choice(['IT', 'HR', 'Finance', 'Sales'], n_rows),
        'hiredate': pd.date_range(start='2010-01-01', periods=n_rows, freq='min'),
        'is_active': np.random.choice([True, False], n_rows)
    })

    metrics = []

    start = time.time()
    df_big.to_csv('main_data.csv', index=False)
    time_write_csv = time.time() - start
    
    start = time.time()
    pd.read_csv('main_data.csv', parse_dates=['hiredate'])
    time_read_csv = time.time() - start
    
    metrics.append({
        'Формат': 'CSV',
        'Размер (MB)': os.path.getsize('main_data.csv') / (1024*1024),
        'Время записи (сек)': time_write_csv,
        'Время чтения (сек)': time_read_csv
    })

    start = time.time()
    df_big.to_parquet('main_data_snappy.parquet', compression='snappy', index=False)
    time_write_parquet = time.time() - start
    
    start = time.time()
    pd.read_parquet('main_data_snappy.parquet')
    time_read_parquet = time.time() - start
    
    metrics.append({
        'Формат': 'Parquet (snappy)',
        'Размер (MB)': os.path.getsize('main_data_snappy.parquet') / (1024*1024),
        'Время записи (сек)': time_write_parquet,
        'Время чтения (сек)': time_read_parquet
    })

    start = time.time()
    with pd.HDFStore('data_store_big.h5', mode='w') as store:
        store.put('main_data', df_big, format='table', 
                  data_columns=['department', 'salary'], track_times=False)
    time_write_hdf = time.time() - start
    
    start = time.time()
    pd.read_hdf('data_store_big.h5', key='main_data')
    time_read_hdf = time.time() - start
    
    metrics.append({
        'Формат': 'HDF5 (table)',
        'Размер (MB)': os.path.getsize('data_store_big.h5') / (1024*1024),
        'Время записи (сек)': time_write_hdf,
        'Время чтения (сек)': time_read_hdf
    })

    start = time.time()
    with pd.HDFStore('data_fixed_big.h5', mode='w') as store:
        store.put('main_data_fixed', df_big, format='fixed', track_times=False)
    time_write_hdf_fixed = time.time() - start
    
    start = time.time()
    pd.read_hdf('data_fixed_big.h5', key='main_data_fixed')
    time_read_hdf_fixed = time.time() - start
    
    metrics.append({
        'Формат': 'HDF5 (fixed)',
        'Размер (MB)': os.path.getsize('data_fixed_big.h5') / (1024*1024),
        'Время записи (сек)': time_write_hdf_fixed,
        'Время чтения (сек)': time_read_hdf_fixed
    })

    #sub-task 6.2
    df_report = pd.DataFrame(metrics).sort_values(by='Размер (MB)')
    df_report['Размер (MB)'] = df_report['Размер (MB)'].round(2)
    df_report['Время записи (сек)'] = df_report['Время записи (сек)'].round(4)
    df_report['Время чтения (сек)'] = df_report['Время чтения (сек)'].round(4)
    
    print("Итоговый отчёт по форматам (1 млн строк):")
    print(df_report.to_string(index=False))
    
    #sub-task 6.3
    print("\nВыводы:")
    print("1. Для аналитики: Parquet (snappy) — лучший выбор. Он быстрый, компактный (в ~3 раза меньше CSV) и поддерживает колоночное чтение (column pruning).")
    print("2. Для обмена данными: CSV — универсален, читается везде, но большой и медленный. JSON — если нужна вложенность, но ещё больше.")
    print("3. Для научных расчётов: HDF5 — удобен для хранения множества объектов и быстрого произвольного доступа (особенно формат table с where).")

task_1_2()
input("Нажмите для продолжения...")
task_3()
input("Нажмите для продолжения...")
task_4()
input("Нажмите для продолжения...")
task_5()
input("Нажмите для продолжения...")
task_6()