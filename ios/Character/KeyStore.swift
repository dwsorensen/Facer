import Foundation
import Security

/// The Google API key, in this device's Keychain and nowhere else: not synced to iCloud, not in
/// preferences, files or logs. Read only at the moment a request needs it.
struct KeyStore {
    var service = "Facer Gemini API key"

    struct Failure: Error, CustomStringConvertible {
        let status: OSStatus
        var description: String {
            switch status {
            case errSecItemNotFound: return "Add your Google API key first."
            case errSecUserCanceled, errSecAuthFailed: return "Facer wasn’t allowed to read the API key from the Keychain."
            default: return "The Keychain gave an error: " + (SecCopyErrorMessageString(status, nil) as String? ?? "\(status)")
            }
        }
    }

    private var item: [CFString: Any] {
        [kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: "gemini",
         kSecAttrSynchronizable: false]
    }

    /// Whether a key is saved. Doesn't read it, so the Mac never asks for permission here.
    var saved: Bool {
        var query = item
        query[kSecReturnAttributes] = true
        return SecItemCopyMatching(query as CFDictionary, nil) == errSecSuccess
    }

    /// On the Mac this can wait for the user to allow it, so call it off the main thread.
    func read() throws -> String {
        var query = item, found: CFTypeRef?
        query[kSecReturnData] = true
        let status = SecItemCopyMatching(query as CFDictionary, &found)
        guard status == errSecSuccess else { throw Failure(status: status) }
        guard let data = found as? Data, let key = String(data: data, encoding: .utf8) else { throw Failure(status: errSecDecode) }
        return key
    }

    func save(_ key: String) throws {
        try delete()
        var new = item
        new[kSecValueData] = Data(key.utf8)
        new[kSecAttrAccessible] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        let status = SecItemAdd(new as CFDictionary, nil)
        guard status == errSecSuccess else { throw Failure(status: status) }
    }

    func delete() throws {
        let status = SecItemDelete(item as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else { throw Failure(status: status) }
    }
}
