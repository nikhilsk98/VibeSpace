# Firebase Auth emulator for local development and integration tests (no Google account or network needed).
# The Auth emulator runs on Node only (no Java). Tokens it issues are unsigned and accepted only when the API runs
# with FIREBASE_AUTH_EMULATOR_HOST set, which never happens on Cloud Run.
FROM node:22-slim
RUN npm install -g firebase-tools@15.38.1 && npm cache clean --force
WORKDIR /srv/firebase
COPY firebase.json .firebaserc ./
EXPOSE 9099
CMD ["firebase", "emulators:start", "--only", "auth", "--project", "vibespace-local"]
