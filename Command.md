## 1. Clone the backend repository

Downloads the project from GitHub to your computer.

```bash
git clone https://github.com/tbharathraj205/-Face-Recognition-SDK-backend
```

---

## 2. Go to the project folder

Changes your current directory to the project.

```bash
cd -Face-Recognition-SDK-backend
```

---

## 3. Create a Python virtual environment

Creates an isolated Python environment for this project.

```bash
python -m venv venv
```

---

## 4. Activate the virtual environment

Activates the virtual environment so packages are installed only for this project.

```bash
venv\Scripts\activate
```

> After activation, you should see `(venv)` at the beginning of your terminal prompt.

---

## 5. Install project dependencies

If the project contains a `requirements.txt` file, install all required packages.

```bash
pip install -r requirements.txt
```

If `requirements.txt` is **not available**, install the required packages manually.

```bash
pip install django djangorestframework numpy opencv-python pillow
```

---


## 6. Create database migration files

Generates migration files based on your Django models.

```bash
python manage.py makemigrations
```

---

## 7. Apply the migrations

Creates the required database tables.

```bash
python manage.py migrate
```

---

## 8. Create an administrator account

Creates a Django admin user. You'll be prompted to enter:

* Username
* Email (optional)
* Password

```bash
python manage.py createsuperuser
```

---

## 9. Start the Django development server

Runs the backend locally.

```bash
python manage.py runserver
```

---

## 10. Open the application

Once the server starts, open the following URL in your browser:

```
http://127.0.0.1:8000
```
---
### 11. Open a new terminal and navigate to the frontend folder

Keep the Django backend running in the first terminal. Open a **new terminal** and move to the `frontend` directory.

```bash
cd .\frontend\
```

---

### 12. Start the frontend HTTP server

Serves the frontend locally on **[http://localhost:5500/frontend.html](http://localhost:5500/frontend.html)**.

```bash
python -m http.server 5500
```
