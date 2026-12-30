import XCTest

final class LibraryUITests: XCTestCase {
    func testTrackerSelection() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launch()
        let settings = app.buttons["Camera settings"]
        XCTAssertTrue(settings.waitForExistence(timeout: 20))
        settings.tap()
        let gpt = app.buttons["GPT"].firstMatch, claude = app.buttons["Claude"].firstMatch
        XCTAssertTrue(gpt.waitForExistence(timeout: 8))
        app.swipeUp()                       // the sheet opens at half height
        XCTAssertTrue(gpt.isSelected != claude.isSelected)
        let first = gpt.isSelected ? gpt : claude, other = gpt.isSelected ? claude : gpt
        saveScreen("Settings")
        other.tap()
        XCTAssertTrue(other.isSelected)
        first.tap()
        XCTAssertTrue(first.isSelected)
        #endif
    }

    func testSelectionAndConfirmation() throws {
        #if targetEnvironment(simulator)
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchArguments = ["-sampleLibrary", "-scanSort", "Newest first"]
        app.launch()
        openLibrary(app)
        XCTAssertTrue(app.buttons["Select"].waitForExistence(timeout: 10))
        // not as a launch argument: those outrank what the app stores, so the menu would do nothing
        app.buttons["Scan Settings"].tap()
        app.buttons["Grid"].tap()
        saveScreen("Grid")
        app.buttons["Scan Settings"].tap()
        app.buttons["List"].tap()
        XCTAssertTrue(app.staticTexts["20261206-130000"].waitForExistence(timeout: 4) || app.buttons.matching(NSPredicate(format: "label CONTAINS '20261206'")).count > 0)
        saveScreen("List")
        app.buttons["Select"].tap()
        app.buttons["Select All"].tap()
        XCTAssertTrue(app.buttons["Export ZIP"].isEnabled)
        saveScreen("Selection")
        app.buttons["Delete copies"].tap()
        app.buttons["Delete from iPhone (6)"].tap()
        XCTAssertTrue(app.buttons["Delete 6 Scans"].waitForExistence(timeout: 5))
        saveScreen("Confirm")
        app.buttons["Cancel"].firstMatch.tap()
        #else
        throw XCTSkip("Synthetic library uses the simulator only.")
        #endif
    }

    func testFavoriteAndBulkShare() throws {
        #if targetEnvironment(simulator)
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchArguments = ["-sampleLibrary", "-scanList", "YES"]
        app.launch()
        openLibrary(app)
        let menu = app.buttons["Scan actions"].firstMatch
        XCTAssertTrue(menu.waitForExistence(timeout: 10))
        menu.tap()
        if app.buttons["Remove Favorite"].exists {
            app.buttons["Remove Favorite"].tap()
            menu.tap()
        }
        app.buttons["Favorite"].tap()
        menu.tap()
        XCTAssertTrue(app.buttons["Remove Favorite"].waitForExistence(timeout: 4))
        app.buttons["Remove Favorite"].tap()
        app.buttons["Select"].tap()
        app.buttons["Select All"].tap()
        app.buttons["Export ZIP"].tap()
        XCTAssertTrue(app.otherElements["ActivityListView"].waitForExistence(timeout: 5) ||
                      app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Facer Scans'")).count > 0 ||
                      app.buttons["Save to Files"].exists)
        saveScreen("Share")
        #else
        throw XCTSkip("Synthetic library uses the simulator only.")
        #endif
    }

    /// Camera -> shelf -> all scans.
    private func openLibrary(_ app: XCUIApplication) {
        let heads = app.buttons["Your heads"]
        XCTAssertTrue(heads.waitForExistence(timeout: 20))
        saveScreen("Camera")
        heads.tap()
        XCTAssertTrue(app.buttons["Scan someone"].waitForExistence(timeout: 10))
        saveScreen("Shelf")
        app.buttons["All scans"].tap()
    }

    private func saveScreen(_ name: String) {
        let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        shot.name = name
        shot.lifetime = .keepAlways
        add(shot)
    }
}
