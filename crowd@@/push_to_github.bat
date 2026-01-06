@echo off
echo ========================================
echo  GitHub Push Script
echo ========================================
echo.
echo Checking if Git is installed...

REM Check if Git is installed
git --version 2>nul
if %errorlevel% neq 0 (
    echo.
    echo ========================================
    echo  ERROR: Git is NOT installed!
    echo ========================================
    echo.
    echo Please install Git first:
    echo 1. Go to: https://git-scm.com/download/win
    echo 2. Download and install Git for Windows
    echo 3. Restart this script after installation
    echo.
    pause
    exit /b 1
)

echo Git is installed! Continuing...
echo.

echo Step 1: Initializing Git repository...
git init

echo.
echo Step 2: Adding all files...
git add .

echo.
echo Step 3: Creating initial commit...
git commit -m "Initial commit: Crowd Management & Disaster Prediction System"

echo.
echo ========================================
echo  IMPORTANT: Next Steps
echo ========================================
echo.
echo 1. Go to: https://github.com/new
echo 2. Create a new repository named: crowd-management-system
echo 3. DO NOT initialize with README
echo 4. Copy the repository URL shown
echo.
set /p GITHUB_USERNAME="Enter your GitHub username: "
set /p REPO_NAME="Enter repository name (default: crowd-management-system): "

if "%REPO_NAME%"=="" set REPO_NAME=crowd-management-system

echo.
echo Step 4: Adding remote origin...
git remote add origin https://github.com/%GITHUB_USERNAME%/%REPO_NAME%.git

echo.
echo Step 5: Setting main branch...
git branch -M main

echo.
echo Step 6: Pushing to GitHub...
echo (You may be prompted for GitHub credentials)
echo.
git push -u origin main 2>&1

if %errorlevel% equ 0 (
    echo.
    echo ========================================
    echo  SUCCESS! 
    echo ========================================
    echo Your project is now on GitHub at:
    echo https://github.com/%GITHUB_USERNAME%/%REPO_NAME%
    echo.
    echo You can view it now in your browser!
    echo.
) else (
    echo.
    echo ========================================
    echo  Push failed!
    echo ========================================
    echo.
    echo Common fixes:
    echo 1. Make sure you created the repository on GitHub first
    echo    Go to: https://github.com/new
    echo 2. Check your internet connection
    echo 3. Verify your GitHub credentials
    echo 4. If repository already exists, try: git push -f origin main
    echo.
)

echo.
echo Press any key to close this window...
pause >nul
