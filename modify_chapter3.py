import json

notebook_path = "/Users/pkcha/Python-Machine-Learning-A-Beginners-Guide-to-Scikit-Learn-Book-Code/CHAPTER 3 DATA PREPARATION .ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

target_cells = {
    "8b709d65": {
        "new_source": [
            "from sklearn.impute import SimpleImputer\n",
            "\n",
            "# Import the data\n",
            "data_impute = cd.load_raw_employee_data()\n",
            "info = cd.get_dataset_info(\"raw_employee\")\n",
            "X = data_impute.drop(columns=info.drop_columns + info.target_columns, axis=1)\n",
            "\n",
            "# Create an imputer object\n",
            "imputer = SimpleImputer(strategy=\"mean\")\n",
            "\n",
            "# Fit the imputer object to the data\n",
            "imputer.fit(X)\n",
            "\n",
            "# Transform the data\n",
            "X_imputed = imputer.transform(X)\n"
        ]
    },
    "dcf26e9d": {
        "new_source": [
            "from sklearn.impute import SimpleImputer\n",
            "\n",
            "# Import the data\n",
            "data_impute = cd.load_raw_employee_data()\n",
            "info = cd.get_dataset_info(\"raw_employee\")\n",
            "X = data_impute.drop(columns=info.drop_columns + info.target_columns, axis=1)\n",
            "\n",
            "# Create an imputer object\n",
            "imputer = SimpleImputer(strategy=\"mean\")\n",
            "\n",
            "# Fit the imputer object to the data\n",
            "imputer.fit(X)\n",
            "\n",
            "# Transform the data\n",
            "X_imputed = imputer.transform(X)\n"
        ]
    },
    "78fb4896": {
        "new_source": [
            "# Remove duplicate rows\n",
            "data_dedup = cd.load_raw_employee_data()\n",
            "\n",
            "# Remove duplicate rows\n",
            "data_dedup = data_dedup.drop_duplicates()\n",
            "\n",
            "# Remove duplicate columns\n",
            "data_dedup = data_dedup.loc[:,~data_dedup.columns.duplicated()]\n",
            "\n",
            "#Remove duplicate records based on a subset of columns\n",
            "info = cd.get_dataset_info(\"raw_employee\")\n",
            "data_dedup = data_dedup.drop_duplicates(subset=info.drop_columns[:3])\n"
        ]
    },
    "1e6773df": {
        "new_source": [
            "# Formatting data - this shows the steps to standardize data\n",
            "data_format = cd.load_raw_employee_data()\n",
            "info = cd.get_dataset_info(\"raw_employee\")\n",
            "\n",
            "#Convert data types\n",
            "data_format[cd.RawEmployeeCols.AGE] = data_format[[cd.RawEmployeeCols.AGE]].astype(int)\n",
            "data_format[cd.RawEmployeeCols.HIRE_DATE] = pd.to_datetime(data_format[cd.RawEmployeeCols.HIRE_DATE])\n",
            "\n",
            "#Encoding categorical variables\n",
            "data_format = pd.get_dummies(data_format, columns=[cd.RawEmployeeCols.EDUCATION_LEVEL])\n",
            "\n",
            "#Standardizing variable names\n",
            "data_format.rename(columns={cd.RawEmployeeCols.EMAIL: 'EMAIL_ID'}, inplace=True)\n",
            "data_format.columns = data_format.columns.str.strip().str.lower().str.replace(' ', '_')\n"
        ]
    }
}

for cell in nb['cells']:
    cell_id = cell.get('id', '')
    if cell_id in target_cells:
        print(f"Modifying cell {cell_id}...")
        cell['source'] = target_cells[cell_id]['new_source']
        cell['execution_count'] = None
        cell['outputs'] = []

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook modified successfully!")
