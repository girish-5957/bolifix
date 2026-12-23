# Security and responsible use

BOLIFIX is an independent research prototype, not a production-secure platform. Do **not** expose the local research FastAPI/SQLite evidence backend on the public internet without separate authentication, authorization, isolation, encryption and deletion protections.

- Never commit `.env`, access keys, private recordings, recovery transcripts with personal information, databases, cached model files, or local secrets.
- Only process speech recordings with permission; research/training requires **separate explicit permission**.
- A confirmed intended value is **not** a word-for-word training reference. Ground truth requires review of the original audio.
- Unknown and unsupported speech cases must remain uncertain. Two recognizers agreeing does not establish correctness.
- Do not use Gnani API outputs to train another model unless the applicable terms permit it.
- Public Showcase deployments must disable unrestricted provider-funded audio processing and prohibit arbitrary access to any private evidence workflow.

For a suspected vulnerability, contact the repository maintainer privately rather than posting recordings or secrets in a public issue.

## Studio v2

Run Studio on loopback in a private workspace with a single trusted operator. It is a research pilot. The legacy v1 database, local research API and Streamlit frontend remain separate and unprotected by the Studio permissions.

Studio encrypts record and detector payloads with Fernet, scopes access by app and role, and checks the encrypted context. The local bootstrap key and role tokens live in the same private directory as the database. This protects the database file in isolation. Someone who controls the workspace, snapshots or the whole directory can still read secrets and act as all users. Application IDs, record IDs, expiry, deployment mappings and pseudonymous audit metadata remain visible to the host. Keep all personal data, credentials, vaults and trained artifacts out of Git, backups and shared development snapshots unless explicitly authorized.

Do not expose these endpoints publicly. Before handling actual customer traffic, implement managed identity and key separation, TLS/WSS, gateway authentication and quotas, privacy review, audit retention, lawful recording and consent verification, deletion of exports and backups, and abuse monitoring. Text heuristics cannot reliably screen secrets or personal data. Never send PINs, passwords, OTPs or private banking data. App tokens and speaker confirmations are assertions by the integrating client. They do not prove who spoke or authorize a transaction.
