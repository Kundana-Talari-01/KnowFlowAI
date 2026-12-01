# KnowFlow Backend

Initial Spring Boot application scaffold for the KnowFlow application API. The Python FastAPI service remains responsible for document processing and RAG. This scaffold does not connect to PostgreSQL or any AI provider.

## Requirements

- Java 21
- Network access on the first wrapper build so Maven Wrapper can download the pinned Maven distribution and project dependencies

## Build and test (Windows PowerShell)

```powershell
cd E:\knowflow-ai\backend\knowflow-backend
.\mvnw.cmd -DskipTests compile
.\mvnw.cmd test
.\mvnw.cmd package
```

Run the local profile:

```powershell
.\mvnw.cmd spring-boot:run -Dspring-boot.run.profiles=local
```

The local service listens on port 8081. Its safe health endpoint is:

```text
http://localhost:8081/actuator/health
```

Only the health actuator endpoint is exposed over HTTP, and health details are hidden. No database, authentication, or AI integration is configured in this initial scaffold.
