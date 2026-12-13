# Storage and software testing
The dashboard and REST API store inspection metadata using SQLite, with inspection_history.sqlite3 in the artifacts directory. Uploaded images themselves are not retained by the API. History can be reviewed in the dashboard or exported to CSV.
Execute python -m unittest discover -s tests -v to run automated tests. There were 10 passing tests: seven API contract tests and three dashboard utility tests. The API tests inject a deterministic fixture rather than testing predictive accuracy. Actual model smoke tests were performed through the CLI, dashboard, local REST API and Dockerized API.
A Windows file-lock issue was fixed by closing SQLite connections explicitly after each transaction.
