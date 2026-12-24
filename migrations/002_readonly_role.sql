GRANT CONNECT ON DATABASE customeriq TO customeriq_readonly;
GRANT USAGE ON SCHEMA public TO customeriq_readonly;
GRANT SELECT ON customers, model_versions, predictions TO customeriq_readonly;